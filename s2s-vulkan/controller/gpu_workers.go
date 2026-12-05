package main

import (
	"encoding/json"
	"net/http"
	"net/url"
)

// gpuWorker handles only pre-created, signed bundle workers. Module lifecycle
// routes retain their own label checks and can't name these services.
func (c *controller) gpuWorker(w http.ResponseWriter, r *http.Request) {
	stage := r.PathValue("stage")
	if stage != "asr" && stage != "tts" && stage != "llm" {
		http.NotFound(w, r)
		return
	}
	image := c.policy.GPUWorkers[stage]
	if !immutableImage.MatchString(image) || c.bundleDigest == "" {
		http.NotFound(w, r)
		return
	}
	name := "aurago-speech-lab-" + stage
	status, body, err := c.dockerRequest(r.Context(), http.MethodGet, "/containers/"+url.PathEscape(name)+"/json", nil)
	if status == http.StatusNotFound {
		http.NotFound(w, r)
		return
	}
	var info dockerInspect
	if err != nil || status != http.StatusOK || json.Unmarshal(body, &info) != nil {
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "GPU worker inspect failed"})
		return
	}
	labels := info.Config.Labels
	_, onNetwork := info.NetworkSettings.Networks[c.network]
	if info.ID == "" || info.Name != "/"+name || info.Config.Image != image || !onNetwork ||
		labels["aurago.managed"] != ownerLabel || labels["aurago.role"] != stage ||
		labels["aurago.bundle"] != c.policy.BundleVersion || labels["aurago.fingerprint"] != c.bundleDigest {
		writeJSON(w, http.StatusForbidden, map[string]string{"error": "GPU worker does not match the installed bundle"})
		return
	}
	if r.Method == http.MethodGet {
		writeJSON(w, http.StatusOK, map[string]bool{"running": info.State.Running})
		return
	}
	action := r.PathValue("action")
	switch action {
	case "start":
	case "stop":
		action = "stop?t=10"
	default:
		http.NotFound(w, r)
		return
	}
	status, _, err = c.dockerRequest(r.Context(), http.MethodPost, "/containers/"+url.PathEscape(info.ID)+"/"+action, nil)
	if err != nil || (status != http.StatusNoContent && status != http.StatusNotModified) {
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "GPU worker action failed"})
		return
	}
	w.WriteHeader(http.StatusNoContent)
}
