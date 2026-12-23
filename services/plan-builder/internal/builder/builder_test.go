package builder

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
)

// fakeBackend records operations and serves a fixed corpus.
type fakeBackend struct {
	observations []Observation
	calls        []string
	approved     []string
	generateErr  error
}

func (f *fakeBackend) Ready(context.Context) (string, error) { return "test-version", nil }

func (f *fakeBackend) Call(_ context.Context, operation string, input, output any) error {
	f.calls = append(f.calls, operation)
	var result any = map[string]string{"status": "ok"}
	switch operation {
	case "pending", "neighbors":
		result = map[string]any{"observations": f.observations}
	case "generate":
		if f.generateErr != nil {
			return f.generateErr
		}
		result = Proposal{Request: "generalized request", Plan: Plan{Steps: []Step{{
			Goal: "finish", Tools: []ToolHint{{Name: "submit_result", Note: "return result"}},
		}}}}
	case "save-draft":
		result = Draft{ID: "plans:draft-1", Status: "draft"}
	case "approve":
		in := input.(map[string]string)
		if in["reviewer"] == "" || in["review_notes"] == "" {
			return &BackendError{Status: 400}
		}
		f.approved = append(f.approved, in["id"])
	}
	raw, err := json.Marshal(result)
	if err != nil {
		return err
	}
	return json.Unmarshal(raw, output)
}

func observation(id string, vector []float64) Observation {
	return Observation{
		Request: Request{
			ID: id, Scope: "background-test", Intent: "cheapest", Text: "request " + id,
			Source: "production", Vector: vector, Namespace: "ns",
		},
		EntryID: "corpus:" + id,
	}
}

func testConfig(autoPublish bool) Config {
	return Config{
		Threshold: 0.9, Minimum: 2, Batch: 8, Groups: 4, Attempts: 3,
		RetentionSeconds: 3600, RetrySeconds: 60, GroupTimeout: 1e9, AutoPublish: autoPublish,
	}
}

func count(values []string, target string) int {
	n := 0
	for _, value := range values {
		if value == target {
			n++
		}
	}
	return n
}

func TestGroupRequiresPairwiseSimilarity(t *testing.T) {
	// b and c are each close to a, but not to each other: a chain must not
	// be merged into one group (complete-link admission).
	a := observation("a", []float64{1, 0})
	b := observation("b", []float64{0.95, 0.312})
	c := observation("c", []float64{0.95, -0.312})
	backend := &fakeBackend{observations: []Observation{a, b, c}}
	builder, err := New(backend, testConfig(false))
	if err != nil {
		t.Fatal(err)
	}
	members, err := builder.group(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	if len(members) != 2 {
		t.Fatalf("group size = %d, want 2 (anchor and one compatible neighbor)", len(members))
	}
}

func TestGroupSkipsDifferentIntent(t *testing.T) {
	a := observation("a", []float64{1, 0})
	b := observation("b", []float64{1, 0.01})
	b.Intent = "fastest"
	backend := &fakeBackend{observations: []Observation{a, b}}
	builder, _ := New(backend, testConfig(false))
	members, err := builder.group(context.Background(), a)
	if err != nil {
		t.Fatal(err)
	}
	if len(members) != 1 {
		t.Fatalf("group size = %d, want 1: operators differ", len(members))
	}
}

func TestRunOnceAutoPublish(t *testing.T) {
	for _, tc := range []struct {
		name      string
		auto      bool
		published int
	}{
		{"manual review", false, 0},
		{"automatic admission", true, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backend := &fakeBackend{observations: []Observation{
				observation("a", []float64{1, 0}), observation("b", []float64{1, 0.01}),
			}}
			builder, err := New(backend, testConfig(tc.auto))
			if err != nil {
				t.Fatal(err)
			}
			report, err := builder.RunOnce(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			if report.Generated != 1 || report.Published != tc.published || len(backend.approved) != tc.published {
				t.Fatalf("report = %+v, approved = %v", report, backend.approved)
			}
		})
	}
}

func TestRunOnceGeneratorFailureIsIsolated(t *testing.T) {
	backend := &fakeBackend{
		observations: []Observation{observation("a", []float64{1, 0}), observation("b", []float64{1, 0.01})},
		generateErr:  errors.New("model unavailable"),
	}
	builder, _ := New(backend, testConfig(true))
	report, err := builder.RunOnce(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if report.Errors != 1 || report.Generated != 0 || count(backend.calls, "approve") != 0 {
		t.Fatalf("report = %+v, calls = %v", report, backend.calls)
	}
	if count(backend.calls, "attempt") != 1 {
		t.Fatal("attempt must be persisted before the model call")
	}
}

func TestValidateRequest(t *testing.T) {
	valid := observation("a", []float64{1, 0}).Request
	if err := ValidateRequest(valid); err != nil {
		t.Fatalf("valid request rejected: %v", err)
	}
	for name, mutate := range map[string]func(*Request){
		"evaluation source": func(r *Request) { r.Source = "evaluation" },
		"foreign scope":     func(r *Request) { r.Scope = "test" },
		"empty text":        func(r *Request) { r.Text = " " },
		"vector without ns": func(r *Request) { r.Namespace = "" },
		"zero vector":       func(r *Request) { r.Vector = []float64{0, 0} },
	} {
		r := valid
		mutate(&r)
		if ValidateRequest(r) == nil {
			t.Errorf("%s: expected rejection", name)
		}
	}
}

func TestValidateTools(t *testing.T) {
	plan := Plan{Steps: []Step{
		{Goal: "find", Tools: []ToolHint{{Name: "search_offers", Note: "n"}}},
		{Goal: "finish", Tools: []ToolHint{{Name: "submit_result", Note: "n"}}},
	}}
	if err := validateTools(plan, []string{"search_offers", "submit_result"}); err != nil {
		t.Fatalf("valid plan rejected: %v", err)
	}
	if validateTools(plan, []string{"submit_result"}) == nil {
		t.Error("unknown tool accepted")
	}
	noFinish := Plan{Steps: plan.Steps[:1]}
	if validateTools(noFinish, []string{"search_offers", "submit_result"}) == nil {
		t.Error("plan without submit_result accepted")
	}
}

func TestPlanConditionsIntent(t *testing.T) {
	if got := len(planConditions("ns", "", 0)); got != 4 {
		t.Fatalf("conditions without intent = %d, want 4", got)
	}
	if got := len(planConditions("ns", UnknownIntent, 0)); got != 4 {
		t.Fatalf("unknown intent must not filter, got %d conditions", got)
	}
	conditions := planConditions("ns", "cheapest", 0)
	if len(conditions) != 5 {
		t.Fatalf("known intent must add a filter, got %d conditions", len(conditions))
	}
	should := conditions[4].GetFilter().GetShould()
	if len(should) != 2 {
		t.Fatalf("intent filter must admit the same operator or an unknown one, got %v", should)
	}
	keywords := should[0].GetField().GetMatch().GetKeywords().GetStrings()
	if len(keywords) != 2 || keywords[0] != "cheapest" || keywords[1] != UnknownIntent {
		t.Fatalf("intent keywords = %v", keywords)
	}
	if should[1].GetIsEmpty().GetKey() != "intent" {
		t.Fatal("plans without an operator must remain eligible")
	}
}
