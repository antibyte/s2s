use super::{provisioned_image, ActiveBackend, BackendStage, LabController, TransitionPhase};
use anyhow::{anyhow, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, OwnedRwLockReadGuard, RwLock};
use tokio::time::Instant;

const LEASE_DURATION: Duration = Duration::from_secs(11 * 60);
const WORK_WAIT: Duration = Duration::from_secs(30);

#[derive(Default)]
pub(super) struct GPUReservation {
    pub(super) use_lock: Arc<RwLock<()>>,
    state: Mutex<ReservationState>,
}

#[derive(Default)]
struct ReservationState {
    lease: Option<(String, Instant)>,
    parked: HashMap<BackendStage, ParkedWorker>,
}

impl ReservationState {
    fn holder(&mut self) -> Option<&str> {
        if self
            .lease
            .as_ref()
            .is_some_and(|(_, until)| *until <= Instant::now())
        {
            self.lease = None;
        }
        self.lease.as_ref().map(|(id, _)| id.as_str())
    }
}

impl GPUReservation {
    pub(super) async fn held(&self) -> bool {
        self.state.lock().await.holder().is_some()
    }
}

#[derive(Clone)]
struct ParkedWorker {
    active: ActiveBackend,
    bundled: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GPUReservationRequest {
    action: String,
    lease: String,
    #[serde(default)]
    stage: String,
}

pub(super) fn stage_name(stage: BackendStage) -> &'static str {
    match stage {
        BackendStage::Asr => "asr",
        BackendStage::Tts => "tts",
        BackendStage::Llm => "llm",
    }
}

impl LabController {
    pub(crate) async fn gpu_reservation_command(
        &self,
        request: GPUReservationRequest,
    ) -> Result<&'static str> {
        if request.lease.len() != 43
            || !request
                .lease
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
        {
            return Err(anyhow!("invalid GPU reservation"));
        }
        if !self.docker_control_enabled {
            return Ok("skipped");
        }
        match request.action.as_str() {
            "hold" => {
                let mut state = self.gpu_reservation.state.lock().await;
                if state.holder().is_some_and(|id| id != request.lease) {
                    return Ok("busy");
                }
                state.lease = Some((request.lease, Instant::now() + LEASE_DURATION));
                Ok("held")
            }
            "release" => {
                let mut state = self.gpu_reservation.state.lock().await;
                if state.holder() == Some(request.lease.as_str()) {
                    state.lease = None;
                }
                Ok("released")
            }
            "park" => {
                let stage = match request.stage.as_str() {
                    "asr" => BackendStage::Asr,
                    "tts" => BackendStage::Tts,
                    "llm" => BackendStage::Llm,
                    _ => return Err(anyhow!("invalid GPU worker stage")),
                };
                self.park_gpu_worker(&request.lease, stage).await
            }
            _ => Err(anyhow!("invalid GPU reservation action")),
        }
    }

    async fn active_worker(&self, stage: BackendStage) -> Option<ActiveBackend> {
        let state = self.state.read().await;
        let (active, phase) = match stage {
            BackendStage::Asr => (&state.asr, state.asr_transition.phase),
            BackendStage::Tts => (&state.tts, state.tts_transition.phase),
            BackendStage::Llm => (&state.llm, state.llm_transition.phase),
        };
        if matches!(phase, TransitionPhase::Idle | TransitionPhase::Ready) {
            active.clone()
        } else {
            None
        }
    }

    async fn park_gpu_worker(&self, lease: &str, stage: BackendStage) -> Result<&'static str> {
        let Ok(_idle) = self.gpu_reservation.use_lock.try_write() else {
            return Ok("busy");
        };
        if self.session_count.load(super::Ordering::SeqCst) != 0 {
            return Ok("busy");
        }
        let Ok(_asr) = self.asr_lock.try_lock() else {
            return Ok("busy");
        };
        let Ok(_tts) = self.tts_lock.try_lock() else {
            return Ok("busy");
        };
        let Ok(_llm) = self.llm_lock.try_lock() else {
            return Ok("busy");
        };
        let Ok(_models) = self.model_lock.try_lock() else {
            return Ok("busy");
        };
        let mut state = self.gpu_reservation.state.lock().await;
        if state.holder() != Some(lease) {
            return Ok("skipped");
        }
        let Some(active) = self.active_worker(stage).await else {
            return Ok("skipped");
        };
        if !matches!(
            active.accelerator.as_str(),
            "cuda" | "vulkan" | "rocm" | "sycl" | "xpu" | "metal"
        ) {
            return Ok("skipped");
        }
        let bundled = active.container.is_empty();
        if bundled {
            let expected = match stage {
                BackendStage::Asr => "confucius-asr",
                BackendStage::Tts => "supertonic",
                BackendStage::Llm => "llama-fallback",
            };
            let endpoint = reqwest::Url::parse(&active.endpoint).ok();
            if endpoint.as_ref().and_then(|url| url.host_str()) != Some(expected)
                || !self.control.bundled_gpu_running(stage).await?
            {
                return Ok("skipped");
            }
        } else {
            let Some(variant) = self.catalog.find(&active.backend_id).and_then(|backend| {
                backend
                    .variants
                    .iter()
                    .find(|variant| variant.id == active.variant_id)
            }) else {
                return Ok("skipped");
            };
            if variant.container != active.container
                || variant.accelerator != active.accelerator
                || !self.control.running(&active.container).await?
            {
                return Ok("skipped");
            }
            let runtime = self.control.runtime_status(&variant.id).await?;
            self.control
                .validate(
                    &active.container,
                    stage,
                    &active.backend_id,
                    provisioned_image(&runtime, &variant.image),
                )
                .await?;
        }
        state.parked.insert(
            stage,
            ParkedWorker {
                active: active.clone(),
                bundled,
            },
        );
        if bundled {
            self.control.bundled_gpu_action(stage, "stop").await?;
            if self.control.bundled_gpu_running(stage).await? {
                state.parked.remove(&stage);
                return Ok("busy");
            }
        } else {
            self.control
                .stop(&active.container, Duration::from_secs(10))
                .await?;
            if self.control.running(&active.container).await? {
                state.parked.remove(&stage);
                return Ok("busy");
            }
        }
        Ok("parked")
    }

    pub(crate) async fn gpu_on_demand(&self, stage: BackendStage) -> bool {
        let state = self.gpu_reservation.state.lock().await;
        state.parked.contains_key(&stage) || self.idle_unload.lock().await.models_parked
    }

    pub(crate) async fn gpu_stack_use(&self) -> Result<OwnedRwLockReadGuard<()>> {
        let until = Instant::now() + WORK_WAIT;
        loop {
            let usage =
                tokio::time::timeout_at(until, self.gpu_reservation.use_lock.clone().read_owned())
                    .await
                    .map_err(|_| anyhow!("speech_lab_gpu_busy"))?;
            if !self.gpu_reservation.held().await {
                return Ok(usage);
            }
            drop(usage);
            if Instant::now() >= until {
                return Err(anyhow!("speech_lab_gpu_busy"));
            }
            tokio::time::sleep_until(until.min(Instant::now() + Duration::from_millis(250))).await;
        }
    }

    // Keep this guard for the entire inference request or interactive session.
    pub(crate) async fn gpu_model_use(
        &self,
        stages: &[BackendStage],
    ) -> Result<OwnedRwLockReadGuard<()>> {
        let until = Instant::now() + WORK_WAIT;
        loop {
            let usage =
                tokio::time::timeout_at(until, self.gpu_reservation.use_lock.clone().read_owned())
                    .await
                    .map_err(|_| anyhow!("speech_lab_gpu_busy"))?;
            let mut state = tokio::time::timeout_at(until, self.gpu_reservation.state.lock())
                .await
                .map_err(|_| anyhow!("speech_lab_gpu_busy"))?;
            let idle_parked = self.idle_unload.lock().await.models_parked;
            let parked = stages.iter().any(|stage| state.parked.contains_key(stage));
            if (parked || idle_parked) && state.holder().is_some() {
                drop(state);
                drop(usage);
                if Instant::now() >= until {
                    return Err(anyhow!("speech_lab_gpu_busy"));
                }
                tokio::time::sleep_until(until.min(Instant::now() + Duration::from_millis(250)))
                    .await;
                continue;
            }
            if idle_parked {
                self.ensure_models_loaded_if_parked().await?;
            }
            for stage in stages {
                if let Some(worker) = state.parked.get(stage).cloned() {
                    self.warm_gpu_worker(*stage, worker).await?;
                    state.parked.remove(stage);
                }
            }
            return Ok(usage);
        }
    }

    async fn warm_gpu_worker(&self, stage: BackendStage, worker: ParkedWorker) -> Result<()> {
        let active = worker.active;
        let Some(current) = self.active_worker(stage).await else {
            return Ok(());
        };
        if current.backend_id != active.backend_id
            || current.variant_id != active.variant_id
            || current.endpoint != active.endpoint
            || current.container != active.container
        {
            return Ok(());
        }
        let backend = self
            .catalog
            .find(&active.backend_id)
            .ok_or_else(|| anyhow!("unknown parked backend"))?;
        let variant = backend
            .variants
            .iter()
            .find(|variant| variant.id == active.variant_id)
            .ok_or_else(|| anyhow!("unknown parked variant"))?;
        if worker.bundled {
            if !self.control.bundled_gpu_running(stage).await? {
                self.control.bundled_gpu_action(stage, "start").await?;
            }
        } else {
            let runtime = self.control.runtime_status(&variant.id).await?;
            self.control
                .validate(
                    &active.container,
                    stage,
                    &active.backend_id,
                    provisioned_image(&runtime, &variant.image),
                )
                .await?;
            if !self.control.running(&active.container).await? {
                self.control.start(&active.container).await?;
            }
        }
        self.wait_for_health_with_timeout(
            backend,
            variant,
            &active.endpoint,
            Duration::from_secs(60),
        )
        .await
    }
}
