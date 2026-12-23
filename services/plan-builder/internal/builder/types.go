package builder

import (
	"encoding/json"
	"errors"
	"math"
	"regexp"
	"strings"
)

var ErrBusy = errors.New("cycle already running")

// UnknownIntent is returned by the Python classifier when no operator rule
// matches; such requests and plans are compared by similarity only.
const UnknownIntent = "other"

// Request is an explicit production observation, optionally with a compatible vector.
type Request struct {
	ID        string    `json:"id"`
	Scope     string    `json:"scope"`
	Intent    string    `json:"intent"`
	Text      string    `json:"text"`
	Source    string    `json:"source"`
	Vector    []float64 `json:"vector,omitempty"`
	Namespace string    `json:"namespace,omitempty"`
}

// Observation carries the stored vector and retry metadata needed by a cycle.
type Observation struct {
	Request
	EntryID    string `json:"entry_id"`
	RetryGroup string `json:"retry_group_id"`
	Attempts   int    `json:"attempts"`
}

type ToolHint struct {
	Name string `json:"name"`
	Note string `json:"note"`
}

type Step struct {
	Goal  string     `json:"goal"`
	Tools []ToolHint `json:"tools"`
}

type Plan struct {
	Steps []Step `json:"steps"`
}

// Proposal contains a strategy generated from a fixed group of source requests.
type Proposal struct {
	Request string          `json:"request"`
	Plan    Plan            `json:"plan"`
	Usage   json.RawMessage `json:"usage"`
}

// Draft is the Qdrant plan record awaiting review or already approved.
type Draft struct {
	ID                string   `json:"id"`
	GroupID           string   `json:"group_id"`
	Scope             string   `json:"scope"`
	Intent            string   `json:"intent"`
	Namespace         string   `json:"namespace"`
	Members           []string `json:"members"`
	SourcePoints      []string `json:"source_points"`
	GenerationVersion string   `json:"generation_version"`
	Proposal
	Status string `json:"status"`
}

// ValidateRequest checks intake bounds without calling a model or storage.
func ValidateRequest(r Request) error {
	if strings.TrimSpace(r.ID) == "" || len(r.ID) > 128 ||
		!strings.HasPrefix(r.Scope, "background-") || len(r.Scope) > 128 ||
		len(r.Intent) > 128 || strings.TrimSpace(r.Text) == "" || len(r.Text) > 16000 ||
		r.Source != "production" || len(r.Namespace) > 256 {
		return errors.New("require id, background- scope, text, source=production")
	}

	if (len(r.Vector) == 0) != (r.Namespace == "") {
		return errors.New("vector and namespace must be supplied together")
	}

	if len(r.Vector) > 0 {
		_, err := unit(r.Vector)
		return err
	}

	return nil
}

func unit(v []float64) ([]float64, error) {
	if len(v) == 0 || len(v) > 8192 {
		return nil, errors.New("invalid vector dimensions")
	}
	norm := 0.0
	for _, x := range v {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return nil, errors.New("nonfinite vector")
		}
		norm += x * x
	}
	if norm == 0 || math.IsInf(norm, 0) {
		return nil, errors.New("invalid vector norm")
	}

	result := make([]float64, len(v))
	for i, x := range v {
		result[i] = x / math.Sqrt(norm)
	}
	return result, nil
}

func cosine(a, b []float64) float64 {
	if len(a) != len(b) {
		return -2
	}
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return math.Max(-1, math.Min(1, s))
}

var toolName = regexp.MustCompile(`^[a-z][a-z0-9_]*$`)

// ValidateProposal checks the transport contract; applicability still needs review.
func ValidateProposal(p Proposal) error {
	if strings.TrimSpace(p.Request) == "" || len(p.Request) > 16000 || len(p.Plan.Steps) == 0 || len(p.Plan.Steps) > 32 {
		return errors.New("invalid proposal")
	}
	for _, s := range p.Plan.Steps {
		if strings.TrimSpace(s.Goal) == "" || len(s.Goal) > 16000 ||
			len(s.Tools) == 0 || len(s.Tools) > 32 {
			return errors.New("invalid step")
		}
		for _, t := range s.Tools {
			if !toolName.MatchString(t.Name) || len(t.Name) > 128 ||
				strings.TrimSpace(t.Note) == "" || len(t.Note) > 16000 {
				return errors.New("invalid tool hint")
			}
		}
	}
	raw, err := json.Marshal(p)
	if err != nil {
		return err
	}
	if len(raw) > 512<<10 {
		return errors.New("proposal too large")
	}

	return nil
}
