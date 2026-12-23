package builder

import (
	"context"
	"errors"
	"math"
	"time"
)

// DirectBackend keeps storage and plan decisions in Go. Only model operations
// cross the Python boundary;
// the executor never receives Qdrant credentials.
type DirectBackend struct {
	Models  *HTTPBackend
	Store   *QdrantStore
	PlanTTL int
}

type modelVector struct {
	Tools          []string  `json:"tools"`
	Vector         []float64 `json:"vector"`
	Namespace      string    `json:"namespace"`
	EmbeddingModel string    `json:"embedding_model"`
	Intent         string    `json:"intent"`
	Usage          any       `json:"usage"`
}

type lookupInput struct {
	Text      string  `json:"text"`
	Scope     string  `json:"scope"`
	Namespace string  `json:"namespace"`
	Threshold float64 `json:"threshold"`
	TopK      int     `json:"top_k"`
	// IntentMatch restricts candidates to plans with the same request operator.
	IntentMatch bool `json:"intent_match"`
}

func (b *DirectBackend) Ready(ctx context.Context) (string, error) {
	if _, err := b.Store.client.ListCollections(ctx); err != nil {
		return "", err
	}
	return b.Models.Ready(ctx)
}

func (b *DirectBackend) vector(ctx context.Context, operation, text, scope, expected string) (modelVector, error) {
	var result modelVector
	input := map[string]string{"text": text, "scope": scope}
	if err := b.Models.Call(ctx, operation, input, &result); err != nil {
		return result, err
	}
	if result.Namespace == "" || result.EmbeddingModel != b.Store.model ||
		(expected != "" && expected != result.Namespace) {
		return result, &BackendError{Status: 400}
	}
	return result, nil
}

func (b *DirectBackend) Call(ctx context.Context, operation string, input, output any) error {
	var result any
	var err error

	switch operation {
	case "generate":
		return b.Models.Call(ctx, operation, input, output)
	case "observe":
		var data struct {
			Observation Request `json:"observation"`
			Retention   int     `json:"retention_seconds"`
		}
		if err = unpack(input, &data); err != nil {
			return err
		}
		vectorOperation := "namespace"
		if len(data.Observation.Vector) == 0 {
			vectorOperation = "embed"
		}
		var metadata modelVector
		metadata, err = b.vector(ctx, vectorOperation, data.Observation.Text, data.Observation.Scope, data.Observation.Namespace)
		if err != nil {
			return err
		}
		if vectorOperation == "embed" {
			data.Observation.Vector = metadata.Vector
			if data.Observation.Intent == "" {
				data.Observation.Intent = metadata.Intent
			}
		}
		data.Observation.Namespace = metadata.Namespace
		result, err = b.Store.Observe(ctx, data.Observation, data.Retention)
	case "pending":
		var data struct {
			Limit int `json:"limit"`
		}
		if err = unpack(input, &data); err != nil {
			return err
		}
		observations, storeErr := b.Store.Pending(ctx, data.Limit)
		result, err = map[string]any{"observations": observations}, storeErr
	case "neighbors":
		var data struct {
			Observation Observation `json:"observation"`
			Threshold   float64     `json:"threshold"`
			Limit       int         `json:"limit"`
		}
		if err = unpack(input, &data); err != nil {
			return err
		}
		observations, storeErr := b.Store.Neighbors(ctx, data.Observation, data.Threshold, data.Limit)
		result, err = map[string]any{"observations": observations}, storeErr
	case "attempt", "defer", "mark":
		var data struct {
			Members  []map[string]string `json:"members"`
			GroupID  string              `json:"group_id"`
			Attempts int                 `json:"attempts"`
			Delay    int                 `json:"delay_seconds"`
			PlanID   string              `json:"plan_id"`
		}
		if err = unpack(input, &data); err != nil {
			return err
		}
		updates := map[string]any{"retry_after": time.Now().Unix() + int64(data.Delay)}
		if operation == "attempt" {
			updates["retry_group_id"] = data.GroupID
			updates["attempts"] = data.Attempts
		}
		if operation == "mark" {
			updates = map[string]any{"processed_plan_id": data.PlanID}
		}
		err = b.Store.Update(ctx, data.Members, updates)
		result = map[string]string{"status": "updated"}
	case "save-draft":
		var data struct {
			Draft
			Retention int `json:"retention_seconds"`
		}
		if err = unpack(input, &data); err != nil {
			return err
		}
		if err = ValidateProposal(data.Proposal); err != nil {
			return err
		}
		var metadata modelVector
		metadata, err = b.vector(ctx, "embed", data.Request, data.Scope, data.Namespace)
		if err != nil {
			return err
		}
		if err := validateTools(data.Plan, metadata.Tools); err != nil {
			return err
		}
		result, err = b.Store.SaveDraft(ctx, data.Draft, metadata.Vector, data.Retention)
	case "draft":
		var data struct {
			ID string `json:"id"`
		}
		if err = unpack(input, &data); err != nil {
			return err
		}
		result, err = b.Store.Draft(ctx, data.ID)
	case "drafts":
		var data struct {
			Limit  int               `json:"limit"`
			Cursor map[string]string `json:"cursor"`
		}
		if err = unpack(input, &data); err != nil {
			return err
		}
		result, err = b.Store.Drafts(ctx, data.Limit, data.Cursor)
	case "approve", "disable":
		var data struct {
			ID       string `json:"id"`
			Reviewer string `json:"reviewer"`
			Notes    string `json:"review_notes"`
		}
		if err = unpack(input, &data); err != nil {
			return err
		}
		var stored map[string]any
		stored, err = b.Store.Draft(ctx, data.ID)
		if err != nil {
			return err
		}
		namespace, _ := stored["namespace"].(string)
		if operation == "approve" {
			scope, _ := stored["scope"].(string)
			var metadata modelVector
			metadata, err = b.vector(ctx, "namespace", "", scope, namespace)
			if err != nil {
				return err
			}
			namespace = metadata.Namespace
			var proposal Proposal
			if unpack(stored, &proposal) != nil || ValidateProposal(proposal) != nil {
				return &BackendError{Status: 400}
			}
			if err := validateTools(proposal.Plan, metadata.Tools); err != nil {
				return err
			}
		}
		result, err = b.Store.Manage(ctx, data.ID, namespace, data.Reviewer, data.Notes, b.PlanTTL, operation == "disable")
	case "lookup":
		var data lookupInput
		if unpack(input, &data) != nil || data.Text == "" || len(data.Text) > 16000 ||
			data.TopK < 1 || data.TopK > 20 || math.IsNaN(data.Threshold) || data.Threshold < -1 || data.Threshold > 1 {
			return &BackendError{Status: 400}
		}
		var metadata modelVector
		metadata, err = b.vector(ctx, "embed", data.Text, data.Scope, data.Namespace)
		if err != nil {
			return err
		}
		intent := ""
		if data.IntentMatch {
			intent = metadata.Intent
		}
		answer, err := b.Store.Search(ctx, metadata.Namespace, intent, metadata.Vector, data.Threshold, data.TopK)
		if err != nil {
			return err
		}
		answer["embedding_usage"] = metadata.Usage
		answer["intent"] = metadata.Intent
		answer["intent_match"] = intent != ""
		result = answer
	case "import":
		var data struct {
			Proposal
			Vector    []float64 `json:"vector"`
			Namespace string    `json:"namespace"`
			Scope     string    `json:"scope"`
			Intent    string    `json:"intent"`
		}
		if err = unpack(input, &data); err != nil {
			return err
		}
		if data.Scope == "" || len(data.Scope) > 128 || len(data.Intent) > 128 {
			return &BackendError{Status: 400}
		}
		var metadata modelVector
		metadata, err = b.vector(ctx, "namespace", "", data.Scope, data.Namespace)
		if err != nil {
			return err
		}
		if err := validateTools(data.Plan, metadata.Tools); err != nil {
			return err
		}
		entry, err := b.Store.Import(ctx, data.Proposal, data.Intent, data.Vector, metadata.Namespace, b.PlanTTL)
		if err != nil {
			return err
		}
		result = map[string]string{"entry_id": entry}
	case "contains":
		var data struct {
			Entries   []string `json:"entries"`
			Namespace string   `json:"namespace"`
		}
		if err = unpack(input, &data); err != nil {
			return err
		}
		present := true
		for _, entry := range data.Entries {
			stored, err := b.Store.Draft(ctx, entry)
			if err != nil || stored["namespace"] != data.Namespace || stored["status"] != "ready" ||
				number(stored["expires_at"]) <= float64(time.Now().Unix()) {
				present = false
				break
			}
		}
		result = map[string]bool{"present": present}
	case "cleanup":
		err = b.Store.Cleanup(ctx)
		result = map[string]string{"status": "completed"}
	default:
		return errors.New("unknown internal operation")
	}

	if err != nil {
		return err
	}
	return unpack(result, output)
}

func validateTools(plan Plan, names []string) error {
	allowed := make(map[string]bool, len(names))
	for _, name := range names {
		allowed[name] = true
	}
	completion := false
	for _, step := range plan.Steps {
		for _, tool := range step.Tools {
			if !allowed[tool.Name] {
				return &BackendError{Status: 400}
			}
			if tool.Name == "submit_result" {
				completion = true
			}
		}
	}
	if !completion {
		return &BackendError{Status: 400}
	}
	return nil
}
