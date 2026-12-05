package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestGPUWorkerRequiresSignedIdentity(t *testing.T) {
	var actions atomic.Int32
	var drift atomic.Bool
	image := "ghcr.io/antibyte/s2s-confucius@sha256:" + strings.Repeat("a", 64)
	c := testController(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			if !strings.HasSuffix(r.URL.Path, "/verified-id/stop") {
				t.Errorf("unexpected Docker action: %s", r.URL.Path)
			}
			actions.Add(1)
			w.WriteHeader(http.StatusNoContent)
			return
		}
		fingerprint := "digest"
		if drift.Load() {
			fingerprint = "wrong"
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"Id": "verified-id", "Name": "/aurago-speech-lab-asr",
			"NetworkSettings": map[string]any{"Networks": map[string]any{"speech-lab": map[string]any{}}},
			"Config": map[string]any{"Image": image, "Labels": map[string]string{
				"aurago.managed": ownerLabel, "aurago.bundle": "test", "aurago.role": "asr", "aurago.fingerprint": fingerprint,
			}},
		})
	}))
	c.policy.GPUWorkers = map[string]string{"asr": image}
	call := func(path, token string) int {
		req := httptest.NewRequest(http.MethodPost, path, nil)
		req.Header.Set("Authorization", "Bearer "+token)
		w := httptest.NewRecorder()
		c.routes().ServeHTTP(w, req)
		return w.Code
	}
	if got := call("/gpu-workers/asr/stop", "wrong"); got != http.StatusUnauthorized {
		t.Fatalf("unauthenticated stop returned %d", got)
	}
	if got := call("/gpu-workers/llm/stop", c.token); got != http.StatusNotFound {
		t.Fatalf("unlisted role returned %d", got)
	}
	drift.Store(true)
	if got := call("/gpu-workers/asr/stop", c.token); got != http.StatusForbidden {
		t.Fatalf("mismatched worker returned %d", got)
	}
	drift.Store(false)
	if got := call("/gpu-workers/asr/stop", c.token); got != http.StatusNoContent || actions.Load() != 1 {
		t.Fatalf("signed worker stop returned %d, actions %d", got, actions.Load())
	}
}
