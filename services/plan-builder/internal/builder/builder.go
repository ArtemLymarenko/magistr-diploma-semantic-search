// Package builder owns one bounded background cycle; Qdrant holds all state.
package builder

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"log/slog"
	"math"
	"sort"
	"sync"
	"time"
)

// Backend provides the shared Python model and Qdrant operations.
type Backend interface {
	Call(context.Context, string, any, any) error
	Ready(context.Context) (string, error)
}

// Config bounds the amount of work and model attempts in one cycle.
type Config struct {
	Threshold        float64
	Minimum          int
	Batch            int
	Groups           int
	Attempts         int
	RetentionSeconds int
	RetrySeconds     int
	GroupTimeout     time.Duration
	// AutoPublish admits a generated draft after the backend repeats the
	// structural and tool-catalog validation; no human review is required.
	AutoPublish bool
}

// AutoReviewer marks plans admitted by programmatic validation.
const AutoReviewer = "auto-validator"

// Report summarizes the last completed cycle.
type Report struct {
	Considered int      `json:"considered"`
	Generated  int      `json:"generated"`
	Published  int      `json:"published"`
	Errors     int      `json:"errors"`
	Drafts     []string `json:"drafts"`
}

// Builder runs one cycle at a time without locking plan management operations.
type Builder struct {
	backend Backend
	config  Config
	cycle   sync.Mutex
	lastMu  sync.Mutex
	last    Report
	trigger chan struct{}
}

// New creates one background builder with bounded work per cycle.
func New(backend Backend, config Config) (*Builder, error) {
	invalidThreshold := math.IsNaN(config.Threshold) || config.Threshold < -1 || config.Threshold > 1
	invalidGroupSize := config.Minimum < 2 || config.Minimum > 24
	invalidBatch := config.Batch < 1 || config.Batch > 64
	invalidGroupLimit := config.Groups < 1 || config.Groups > 16
	invalidAttempts := config.Attempts < 1 || config.Attempts > 20
	invalidRetention := config.RetentionSeconds < 1 || config.RetentionSeconds > 30*86400
	invalidRetry := config.RetrySeconds < 1 || config.RetrySeconds > 86400

	if backend == nil || invalidThreshold || invalidGroupSize || invalidBatch ||
		invalidGroupLimit || invalidAttempts || invalidRetention || invalidRetry ||
		config.GroupTimeout <= 0 {
		return nil, errors.New("invalid cycle configuration")
	}

	return &Builder{
		backend: backend,
		config:  config,
		trigger: make(chan struct{}, 1),
	}, nil
}

// Trigger schedules at most one additional cycle while the current cycle runs.
func (b *Builder) Trigger() {
	select {
	case b.trigger <- struct{}{}:
	default:
	}
}

// Last returns an independent snapshot of the latest cycle report.
func (b *Builder) Last() Report {
	b.lastMu.Lock()
	defer b.lastMu.Unlock()
	out := b.last
	out.Drafts = append([]string{}, b.last.Drafts...)
	return out
}

// Run owns the background loop until ctx is canceled.
func (b *Builder) Run(ctx context.Context, interval time.Duration) {
	var ticker *time.Ticker
	var ticks <-chan time.Time
	if interval > 0 {
		ticker = time.NewTicker(interval)
		ticks = ticker.C
		defer ticker.Stop()
	}
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticks:
		case <-b.trigger:
		}
		report, err := b.RunOnce(ctx)
		if err != nil && ctx.Err() == nil {
			slog.Error("background cycle failed", "error", err)
		}
		if ctx.Err() == nil {
			slog.Info("background cycle finished", "generated", report.Generated, "errors", report.Errors)
		}
	}
}

// RunOnce processes a bounded corpus batch and preserves per-group retry limits.
func (b *Builder) RunOnce(ctx context.Context) (report Report, err error) {
	if !b.cycle.TryLock() {
		return report, ErrBusy
	}
	defer b.cycle.Unlock()

	report.Drafts = []string{}
	defer func() {
		b.lastMu.Lock()
		b.last = report
		b.lastMu.Unlock()
	}()

	version, err := b.backend.Ready(ctx)
	if err != nil {
		return report, err
	}

	var pending struct {
		Observations []Observation `json:"observations"`
	}
	if err = b.backend.Call(ctx, "pending", map[string]int{"limit": b.config.Batch}, &pending); err != nil {
		return report, err
	}

	visited := map[string]bool{}
	groups := 0
	for _, anchor := range pending.Observations {
		if ctx.Err() != nil {
			return report, ctx.Err()
		}
		if visited[anchor.EntryID] {
			continue
		}
		report.Considered++
		groupCtx, cancel := context.WithTimeout(ctx, b.config.GroupTimeout)
		members, groupErr := b.group(groupCtx, anchor)
		for _, member := range members {
			visited[member.EntryID] = true
		}
		if groupErr == nil && len(members) < b.config.Minimum {
			groupErr = b.deferMembers(groupCtx, []Observation{anchor})
		} else if groupErr == nil {
			groups++
			var draft Draft
			draft, groupErr = b.generate(groupCtx, members, version)
			if groupErr == nil && draft.ID != "" {
				report.Generated++
				report.Drafts = append(report.Drafts, draft.ID)
				if b.config.AutoPublish {
					if groupErr = b.publish(groupCtx, draft.ID); groupErr == nil {
						report.Published++
					}
				}
			}
		}
		cancel()
		if groupErr != nil {
			report.Errors++
			slog.Error("group skipped", "error", groupErr)
		}
		if groups >= b.config.Groups {
			break
		}
	}

	var out map[string]any
	if err = b.backend.Call(ctx, "cleanup", map[string]any{}, &out); err != nil {
		report.Errors++
	}

	return report, err
}

// publish activates a saved draft. The backend validates the proposal schema
// and the current tool catalog again before the status becomes ready.
func (b *Builder) publish(ctx context.Context, id string) error {
	var out map[string]any
	return b.backend.Call(ctx, "approve", map[string]string{
		"id":           id,
		"reviewer":     AutoReviewer,
		"review_notes": "schema and tool catalog validated automatically",
	}, &out)
}

func (b *Builder) group(ctx context.Context, anchor Observation) ([]Observation, error) {
	if err := ValidateRequest(anchor.Request); err != nil {
		return nil, err
	}

	v, err := unit(anchor.Vector)
	if err != nil {
		return nil, err
	}
	anchor.Vector = v

	var out struct {
		Observations []Observation `json:"observations"`
	}
	if err = b.backend.Call(ctx, "neighbors", map[string]any{
		"observation": anchor,
		"threshold":   b.config.Threshold,
		"limit":       24,
	}, &out); err != nil {
		return nil, err
	}

	// Recovery may have marked this anchor from a saved draft. Do not reuse
	// the stale pending snapshot when it is absent from current neighbors.
	found := false
	for _, o := range out.Observations {
		if o.EntryID == anchor.EntryID {
			found = true
		}
	}
	if !found {
		return nil, nil
	}
	sort.Slice(out.Observations, func(i, j int) bool {
		return out.Observations[i].EntryID < out.Observations[j].EntryID
	})
	members := []Observation{anchor}
	seen := map[string]bool{anchor.EntryID: true}
	for _, o := range out.Observations {
		if seen[o.EntryID] || o.Namespace != anchor.Namespace || o.Scope != anchor.Scope || o.Intent != anchor.Intent {
			continue
		}
		if ValidateRequest(o.Request) != nil {
			continue
		}
		vector, err := unit(o.Vector)
		if err != nil {
			continue
		}
		o.Vector = vector
		ok := true
		for _, m := range members {
			if cosine(o.Vector, m.Vector) < b.config.Threshold {
				ok = false
				break
			}
		}
		if ok {
			members = append(members, o)
			seen[o.EntryID] = true
		}
	}

	return members, nil
}

func memberRefs(members []Observation) []map[string]string {
	out := make([]map[string]string, len(members))
	for i, m := range members {
		out[i] = map[string]string{"entry_id": m.EntryID}
	}
	return out
}

func (b *Builder) deferMembers(ctx context.Context, members []Observation) error {
	var out map[string]any
	return b.backend.Call(ctx, "defer", map[string]any{
		"members":       memberRefs(members),
		"delay_seconds": min(86400, b.config.RetrySeconds*5),
	}, &out)
}

func (b *Builder) generate(ctx context.Context, members []Observation, version string) (Draft, error) {
	sort.Slice(members, func(i, j int) bool {
		return members[i].EntryID < members[j].EntryID
	})
	memberIDs := make([]string, len(members))
	sourcePoints := make([]string, len(members))
	requests := make([]Request, len(members))
	for i, m := range members {
		memberIDs[i] = m.ID
		sourcePoints[i] = m.EntryID
		r := m.Request
		r.Vector = nil
		requests[i] = r
	}

	first := members[0]
	key, _ := json.Marshal([]any{
		first.Namespace,
		first.Scope,
		first.Intent,
		sourcePoints,
		version,
		b.config.Threshold,
		"ann-complete-v1",
	})
	hash := sha256.Sum256(key)
	groupID := hex.EncodeToString(hash[:])

	attempts := 0
	for _, m := range members {
		if m.RetryGroup == groupID {
			attempts = max(attempts, m.Attempts)
		}
	}
	if attempts >= b.config.Attempts {
		return Draft{}, b.deferMembers(ctx, members)
	}

	var updated map[string]any
	// Persist the attempt before spending model tokens. An interrupted call
	// can consume an attempt, but it cannot reset the saved retry budget.
	if err := b.backend.Call(ctx, "attempt", map[string]any{
		"members":       memberRefs(members),
		"group_id":      groupID,
		"attempts":      attempts + 1,
		"delay_seconds": b.config.RetrySeconds,
	}, &updated); err != nil {
		return Draft{}, err
	}

	var proposal Proposal
	if err := b.backend.Call(ctx, "generate", map[string]any{
		"observations":       requests,
		"generation_version": version,
	}, &proposal); err != nil {
		return Draft{}, err
	}
	if err := ValidateProposal(proposal); err != nil {
		return Draft{}, err
	}

	input := map[string]any{
		"group_id":           groupID,
		"scope":              first.Scope,
		"intent":             first.Intent,
		"namespace":          first.Namespace,
		"members":            memberIDs,
		"source_points":      sourcePoints,
		"generation_version": version,
		"request":            proposal.Request,
		"plan":               proposal.Plan,
		"usage":              proposal.Usage,
		"retention_seconds":  b.config.RetentionSeconds,
	}
	var draft Draft
	if err := b.backend.Call(ctx, "save-draft", input, &draft); err != nil {
		return Draft{}, err
	}
	if draft.ID == "" {
		return Draft{}, errors.New("missing draft id")
	}
	if err := b.backend.Call(ctx, "mark", map[string]any{
		"members": memberRefs(members),
		"plan_id": draft.ID,
	}, &updated); err != nil {
		return draft, err
	}

	return draft, nil
}
