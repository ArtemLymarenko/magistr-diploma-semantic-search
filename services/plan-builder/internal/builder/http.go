package builder

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// HTTPBackend reuses one HTTP client for bounded calls to the Python bridge.
type HTTPBackend struct {
	URL    string
	Token  string
	Client *http.Client
}

// BackendError exposes a status code without leaking provider response bodies.
type BackendError struct {
	Status int
}

func (e *BackendError) Error() string {
	return fmt.Sprintf("bridge HTTP %d", e.Status)
}

func (b *HTTPBackend) Call(ctx context.Context, operation string, input, output any) error {
	raw, err := json.Marshal(input)
	if err != nil {
		return err
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(b.URL, "/")+"/v1/"+operation, strings.NewReader(string(raw)))
	if err != nil {
		return err
	}

	request.Header.Set("Authorization", "Bearer "+b.Token)
	request.Header.Set("Content-Type", "application/json")
	response, err := b.Client.Do(request)
	if err != nil {
		return fmt.Errorf("bridge %s: %w", operation, err)
	}
	defer response.Body.Close()

	if response.StatusCode != 200 {
		return &BackendError{Status: response.StatusCode}
	}

	return json.NewDecoder(io.LimitReader(response.Body, 32<<20)).Decode(output)
}

func (b *HTTPBackend) Ready(ctx context.Context) (string, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(b.URL, "/")+"/readyz", nil)
	if err != nil {
		return "", err
	}
	response, err := b.Client.Do(request)
	if err != nil {
		return "", err
	}
	defer response.Body.Close()

	if response.StatusCode != 200 {
		return "", errors.New("bridge not ready")
	}
	var out struct {
		Version string `json:"generation_version"`
	}
	err = json.NewDecoder(io.LimitReader(response.Body, 4096)).Decode(&out)
	if err == nil && out.Version == "" {
		err = errors.New("missing generator version")
	}
	return out.Version, err
}

// Handler exposes intake, cycle control and short plan management operations.
func Handler(b *Builder, token string) http.Handler {
	mux := http.NewServeMux()
	respond := func(w http.ResponseWriter, status int, data any) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_ = json.NewEncoder(w).Encode(data)
	}

	failure := func(w http.ResponseWriter, err error) {
		code := 502
		var backend *BackendError
		if errors.As(err, &backend) && backend.Status >= 400 && backend.Status < 500 {
			code = backend.Status
		}
		respond(w, code, map[string]string{"error": http.StatusText(code)})
	}

	decode := func(w http.ResponseWriter, r *http.Request, value any) bool {
		r.Body = http.MaxBytesReader(w, r.Body, 1<<20)
		decoder := json.NewDecoder(r.Body)
		decoder.DisallowUnknownFields()

		if err := decoder.Decode(value); err != nil {
			respond(w, http.StatusBadRequest, map[string]string{"error": "single valid JSON object required"})
			return false
		}

		if err := decoder.Decode(new(any)); err != io.EOF {
			respond(w, 400, map[string]string{"error": "single valid JSON object required"})
			return false
		}
		return true
	}

	proxy := func(w http.ResponseWriter, r *http.Request, operation string, input any) {
		var out json.RawMessage
		if err := b.backend.Call(r.Context(), operation, input, &out); err != nil {
			failure(w, err)
			return
		}
		respond(w, 200, out)
	}

	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		respond(w, http.StatusOK, map[string]string{"status": "ok"})
	})

	mux.HandleFunc("GET /readyz", func(w http.ResponseWriter, r *http.Request) {
		if _, err := b.backend.Ready(r.Context()); err != nil {
			respond(w, 503, map[string]string{"status": "not ready"})
			return
		}
		respond(w, 200, map[string]string{"status": "ready"})
	})

	mux.HandleFunc("POST /v1/observations", func(w http.ResponseWriter, r *http.Request) {
		var in Request
		if !decode(w, r, &in) {
			return
		}
		if err := ValidateRequest(in); err != nil {
			respond(w, 400, map[string]string{"error": err.Error()})
			return
		}

		var out Observation
		if err := b.backend.Call(r.Context(), "observe", map[string]any{
			"observation":       in,
			"retention_seconds": b.config.RetentionSeconds,
		}, &out); err != nil {
			failure(w, err)
			return
		}
		respond(w, 201, out)
	})

	mux.HandleFunc("POST /v1/build", func(w http.ResponseWriter, r *http.Request) {
		b.Trigger()
		respond(w, 202, map[string]string{"status": "scheduled"})
	})

	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		respond(w, http.StatusOK, b.Last())
	})

	for route, operation := range map[string]string{
		"POST /v1/plans/lookup":   "lookup",
		"POST /v1/plans/import":   "import",
		"POST /v1/plans/contains": "contains",
	} {
		mux.HandleFunc(route, func(w http.ResponseWriter, r *http.Request) {
			var input map[string]any
			if !decode(w, r, &input) {
				return
			}
			proxy(w, r, operation, input)
		})
	}

	mux.HandleFunc("GET /v1/drafts", func(w http.ResponseWriter, r *http.Request) {
		var cursor map[string]string
		if raw := r.URL.Query().Get("cursor"); raw != "" {
			if len(raw) > 512 || json.Unmarshal([]byte(raw), &cursor) != nil {
				respond(w, 400, map[string]string{"error": "invalid cursor"})
				return
			}
		}

		proxy(w, r, "drafts", map[string]any{"limit": 32, "cursor": cursor})
	})

	mux.HandleFunc("GET /v1/drafts/{id}", func(w http.ResponseWriter, r *http.Request) {
		proxy(w, r, "draft", map[string]string{"id": r.PathValue("id")})
	})

	mux.HandleFunc("POST /v1/drafts/{id}/publish", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Reviewer string `json:"reviewer"`
			Notes    string `json:"review_notes"`
		}
		if !decode(w, r, &in) {
			return
		}
		if strings.TrimSpace(in.Reviewer) == "" || strings.TrimSpace(in.Notes) == "" ||
			len(in.Reviewer) > 256 || len(in.Notes) > 16000 {
			respond(w, 400, map[string]string{"error": "reviewer and review_notes required"})
			return
		}

		proxy(w, r, "approve", map[string]string{
			"id":           r.PathValue("id"),
			"reviewer":     in.Reviewer,
			"review_notes": in.Notes,
		})
	})

	mux.HandleFunc("POST /v1/drafts/{id}/disable", func(w http.ResponseWriter, r *http.Request) {
		proxy(w, r, "disable", map[string]string{"id": r.PathValue("id")})
	})

	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/healthz" && r.URL.Path != "/readyz" &&
			subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+token)) != 1 {
			respond(w, 401, map[string]string{"error": "unauthorized"})
			return
		}

		ctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
		defer cancel()
		mux.ServeHTTP(w, r.WithContext(ctx))
	})
}
