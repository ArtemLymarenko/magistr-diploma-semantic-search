package builder

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
	q "github.com/qdrant/go-client/qdrant"
)

// QdrantStore owns corpus records, plan records and their lifecycle.
// The prototype runs one Go instance;
// these mutexes are not distributed locks.
type QdrantStore struct {
	client      *q.Client
	prefix      string
	model       string
	intake      sync.Mutex
	management  sync.Mutex
	collections sync.Mutex
}

func NewQdrantStore(client *q.Client, prefix, model string) (*QdrantStore, error) {
	if client == nil || !regexp.MustCompile(`^[A-Za-z][A-Za-z0-9_-]{0,63}$`).MatchString(prefix) || model == "" {
		return nil, errors.New("invalid Qdrant configuration")
	}
	return &QdrantStore{client: client, prefix: prefix, model: model}, nil
}

func pointer[T any](value T) *T { return &value }

func (s *QdrantStore) base(kind string) string {
	encoded, _ := json.Marshal(s.model)
	hash := sha256.Sum256(encoded)
	return s.prefix + "_" + kind + "_" + hex.EncodeToString(hash[:])[:12] + "_"
}

func (s *QdrantStore) collection(kind string, dimensions int) string {
	return fmt.Sprintf("%s%d", s.base(kind), dimensions)
}

func (s *QdrantStore) ensure(ctx context.Context, kind string, dimensions int) (string, error) {
	s.collections.Lock()
	defer s.collections.Unlock()

	name := s.collection(kind, dimensions)
	exists, err := s.client.CollectionExists(ctx, name)
	if err != nil {
		return "", err
	}
	if !exists {
		err = s.client.CreateCollection(ctx, &q.CreateCollection{
			CollectionName: name,
			VectorsConfig: q.NewVectorsConfig(&q.VectorParams{
				Size:     uint64(dimensions),
				Distance: q.Distance_Cosine,
			}),
		})
		if err != nil {
			return "", err
		}
	}

	info, err := s.client.GetCollectionInfo(ctx, name)
	if err != nil {
		return "", err
	}
	params := info.GetConfig().GetParams().GetVectorsConfig().GetParams()
	if params.GetSize() != uint64(dimensions) || params.GetDistance() != q.Distance_Cosine {
		return "", errors.New("incompatible vector collection")
	}

	for _, field := range []string{"namespace", "scope", "intent", "status", "processed_plan_id", "source_points", "source"} {
		_, err = s.client.CreateFieldIndex(ctx, &q.CreateFieldIndexCollection{
			CollectionName: name,
			FieldName:      field,
			FieldType:      pointer(q.FieldType_FieldTypeKeyword),
			Wait:           pointer(true),
		})
		if err != nil {
			return "", err
		}
	}
	for _, field := range []string{"expires_at", "retain_until", "retry_after"} {
		_, err = s.client.CreateFieldIndex(ctx, &q.CreateFieldIndexCollection{
			CollectionName: name,
			FieldName:      field,
			FieldType:      pointer(q.FieldType_FieldTypeFloat),
			Wait:           pointer(true),
		})
		if err != nil {
			return "", err
		}
	}
	return name, nil
}

func object(value any) (map[string]any, error) {
	raw, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	var result map[string]any
	err = json.Unmarshal(raw, &result)
	return result, err
}

func payload(values map[string]*q.Value) map[string]any {
	result := make(map[string]any, len(values))
	for name, value := range values {
		result[name] = value.AsInterface()
	}
	return result
}

func unpack(data any, target any) error {
	raw, err := json.Marshal(data)
	if err != nil {
		return err
	}
	return json.Unmarshal(raw, target)
}

func dense(vector []float64) []float32 {
	result := make([]float32, len(vector))
	for index, value := range vector {
		result[index] = float32(value)
	}
	return result
}

func storedObservation(collection string, point *q.RetrievedPoint) (Observation, error) {
	var observation Observation
	if err := unpack(payload(point.Payload), &observation); err != nil {
		return observation, err
	}
	observation.EntryID = collection + ":" + point.Id.GetUuid()
	vector := point.Vectors.GetVector().GetDenseVector().GetData()
	observation.Vector = make([]float64, len(vector))
	for index, value := range vector {
		observation.Vector[index] = float64(value)
	}
	return observation, nil
}

func (s *QdrantStore) parse(entry, kind string) (string, *q.PointId, error) {
	collection, id, ok := strings.Cut(entry, ":")
	if !ok || !strings.HasPrefix(collection, s.base(kind)) {
		return "", nil, &BackendError{Status: 400}
	}
	if _, err := uuid.Parse(id); err != nil {
		return "", nil, &BackendError{Status: 400}
	}
	return collection, q.NewID(id), nil
}

func (s *QdrantStore) get(ctx context.Context, entry, kind string) (*q.RetrievedPoint, error) {
	collection, id, err := s.parse(entry, kind)
	if err != nil {
		return nil, err
	}
	exists, err := s.client.CollectionExists(ctx, collection)
	if err != nil {
		return nil, err
	}
	if !exists {
		return nil, &BackendError{Status: 404}
	}
	points, err := s.client.Get(ctx, &q.GetPoints{
		CollectionName: collection,
		Ids: []*q.PointId{
			id,
		},
		WithPayload: q.NewWithPayload(true),
		WithVectors: q.NewWithVectors(true),
	})
	if err != nil {
		return nil, err
	}
	if len(points) == 0 {
		return nil, &BackendError{Status: 404}
	}
	return points[0], nil
}

func (s *QdrantStore) put(ctx context.Context, collection, id string, vector []float64, data map[string]any) error {
	values, err := q.TryValueMap(data)
	if err != nil {
		return err
	}
	_, err = s.client.Upsert(ctx, &q.UpsertPoints{
		CollectionName: collection,
		Wait:           pointer(true),
		Points: []*q.PointStruct{
			{Id: q.NewID(id), Vectors: q.NewVectors(dense(vector)...), Payload: values},
		},
	})
	return err
}

func (s *QdrantStore) Observe(ctx context.Context, request Request, retention int) (Observation, error) {
	s.intake.Lock()
	defer s.intake.Unlock()

	vector, err := unit(request.Vector)
	if err != nil {
		return Observation{}, err
	}
	request.Vector = vector
	collection, err := s.ensure(ctx, "requests", len(vector))
	if err != nil {
		return Observation{}, err
	}
	id := uuid.NewSHA1(uuid.NameSpaceURL, []byte(request.Namespace+":request:"+request.ID)).String()
	entry := collection + ":" + id
	data, err := object(request)
	if err != nil {
		return Observation{}, err
	}
	encoded, err := json.Marshal(data)
	if err != nil {
		return Observation{}, err
	}
	fingerprint := sha256.Sum256(encoded)
	old, err := s.get(ctx, entry, "requests")
	if err == nil {
		if old.Payload["fingerprint"].GetStringValue() != hex.EncodeToString(fingerprint[:]) {
			return Observation{}, &BackendError{Status: 409}
		}
		return storedObservation(collection, old)
	}
	var missing *BackendError
	if !errors.As(err, &missing) || missing.Status != 404 {
		return Observation{}, err
	}

	data["fingerprint"] = hex.EncodeToString(fingerprint[:])
	data["expires_at"] = time.Now().Unix() + int64(retention)
	data["created_at"] = time.Now().UnixNano()
	data["processed_plan_id"] = ""
	data["retry_after"] = 0
	data["attempts"] = 0
	if err = s.put(ctx, collection, id, vector, data); err != nil {
		return Observation{}, err
	}
	return Observation{Request: request, EntryID: entry}, nil
}

func after(field string, instant int64) *q.Condition {
	return q.NewRange(field, &q.Range{
		Gt: pointer(float64(instant)),
	})
}

func (s *QdrantStore) list(ctx context.Context, kind string) ([]string, error) {
	names, err := s.client.ListCollections(ctx)
	if err != nil {
		return nil, err
	}
	var result []string
	for _, name := range names {
		if strings.HasPrefix(name, s.base(kind)) {
			result = append(result, name)
		}
	}
	sort.Strings(result)
	return result, nil
}

func (s *QdrantStore) Pending(ctx context.Context, limit int) ([]Observation, error) {
	collections, err := s.list(ctx, "requests")
	if err != nil {
		return nil, err
	}
	result := []Observation{}
	for _, name := range collections {
		points, err := s.client.Scroll(ctx, &q.ScrollPoints{
			CollectionName: name,
			Limit:          pointer(uint32(limit)),
			WithPayload:    q.NewWithPayload(true),
			WithVectors:    q.NewWithVectors(true),
			Filter: &q.Filter{
				Must: []*q.Condition{
					q.NewMatch("source", "production"),
					q.NewMatch("processed_plan_id", ""),
					after("expires_at", time.Now().Unix()),
					q.NewRange("retry_after", &q.Range{
						Lte: pointer(float64(time.Now().Unix())),
					}),
				},
			},
		})
		if err != nil {
			return nil, err
		}
		for _, point := range points {
			observation, err := storedObservation(name, point)
			if err != nil {
				return nil, err
			}
			result = append(result, observation)
		}
	}
	if len(result) > limit {
		result = result[:limit]
	}
	return s.recover(ctx, result)
}

func (s *QdrantStore) Neighbors(ctx context.Context, anchor Observation, threshold float64, limit int) ([]Observation, error) {
	name := s.collection("requests", len(anchor.Vector))
	points, err := s.client.Query(ctx, &q.QueryPoints{
		CollectionName: name,
		Query:          q.NewQuery(dense(anchor.Vector)...),
		Limit:          pointer(uint64(limit)),
		ScoreThreshold: pointer(float32(threshold)),
		WithPayload:    q.NewWithPayload(true),
		WithVectors:    q.NewWithVectors(true),
		Filter: &q.Filter{
			Must: []*q.Condition{
				q.NewMatch("namespace", anchor.Namespace),
				q.NewMatch("scope", anchor.Scope),
				q.NewMatch("intent", anchor.Intent),
				q.NewMatch("processed_plan_id", ""),
				after("expires_at", time.Now().Unix()),
			},
		},
	})
	if err != nil {
		return nil, err
	}
	result := []Observation{}
	for _, point := range points {
		observation, err := storedObservation(name, &q.RetrievedPoint{
			Id:      point.Id,
			Payload: point.Payload,
			Vectors: point.Vectors,
		})
		if err != nil {
			return nil, err
		}
		result = append(result, observation)
	}
	return s.recover(ctx, result)
}

func (s *QdrantStore) Update(ctx context.Context, members []map[string]string, values map[string]any) error {
	groups := map[string][]*q.PointId{}
	for _, member := range members {
		collection, id, err := s.parse(member["entry_id"], "requests")
		if err != nil {
			return err
		}
		groups[collection] = append(groups[collection], id)
	}
	data, err := q.TryValueMap(values)
	if err != nil {
		return err
	}
	for collection, ids := range groups {
		_, err = s.client.SetPayload(ctx, &q.SetPayloadPoints{
			CollectionName: collection,
			Wait:           pointer(true),
			PointsSelector: q.NewPointsSelector(ids...),
			Payload:        data,
		})
		if err != nil {
			return err
		}
	}
	return nil
}

func (s *QdrantStore) recover(ctx context.Context, observations []Observation) ([]Observation, error) {
	refs := make([]string, len(observations))
	for index, observation := range observations {
		refs[index] = observation.EntryID
	}
	if len(refs) == 0 {
		return observations, nil
	}
	collections, err := s.list(ctx, "plans")
	if err != nil {
		return nil, err
	}
	used := map[string]bool{}
	for _, name := range collections {
		iterator := s.client.ScrollAll(ctx, &q.ScrollPoints{
			CollectionName: name,
			Limit:          pointer(uint32(64)),
			WithPayload:    q.NewWithPayload(true),
			Filter: &q.Filter{
				Must: []*q.Condition{
					q.NewMatchKeywords("source_points", refs...),
					after("retain_until", time.Now().Unix()),
				},
			},
		})
		for {
			points, err := iterator.Next()
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				return nil, err
			}
			if len(points) == 0 {
				break
			}
			for _, point := range points {
				var draft Draft
				if err = unpack(payload(point.Payload), &draft); err != nil {
					return nil, err
				}
				members := []map[string]string{}
				for _, ref := range draft.SourcePoints {
					for _, observation := range observations {
						if ref == observation.EntryID {
							used[ref] = true
							members = append(members, map[string]string{"entry_id": ref})
						}
					}
				}
				if err = s.Update(ctx, members, map[string]any{
					"processed_plan_id": name + ":" + point.Id.GetUuid(),
				}); err != nil {
					return nil, err
				}
			}
		}
	}
	result := []Observation{}
	for _, observation := range observations {
		if !used[observation.EntryID] {
			result = append(result, observation)
		}
	}
	return result, nil
}

func (s *QdrantStore) SaveDraft(ctx context.Context, draft Draft, vector []float64, retention int) (map[string]any, error) {
	s.management.Lock()
	defer s.management.Unlock()

	collection, err := s.ensure(ctx, "plans", len(vector))
	if err != nil {
		return nil, err
	}
	id := uuid.NewSHA1(uuid.NameSpaceURL, []byte(draft.Namespace+":plan:"+draft.GroupID)).String()
	entry := collection + ":" + id
	old, err := s.get(ctx, entry, "plans")
	if err == nil {
		result := payload(old.Payload)
		result["id"] = entry
		return result, nil
	}
	var missing *BackendError
	if !errors.As(err, &missing) || missing.Status != 404 {
		return nil, err
	}
	data, err := object(draft)
	if err != nil {
		return nil, err
	}
	data["status"] = "draft"
	data["active"] = false
	data["expires_at"] = 0
	data["retain_until"] = time.Now().Unix() + int64(retention)
	data["created_at"] = time.Now().Unix()
	if err = s.put(ctx, collection, id, vector, data); err != nil {
		return nil, err
	}
	data["id"] = entry
	return data, nil
}

func (s *QdrantStore) Draft(ctx context.Context, entry string) (map[string]any, error) {
	point, err := s.get(ctx, entry, "plans")
	if err != nil {
		return nil, err
	}
	data := payload(point.Payload)
	data["id"] = entry
	return data, nil
}

func number(value any) float64 {
	switch value := value.(type) {
	case float64:
		return value
	case int64:
		return float64(value)
	case int:
		return float64(value)
	}
	return 0
}

func (s *QdrantStore) Manage(ctx context.Context, entry, namespace, reviewer, notes string, ttl int, disable bool) (map[string]any, error) {
	s.management.Lock()
	defer s.management.Unlock()

	data, err := s.Draft(ctx, entry)
	if err != nil {
		return nil, err
	}
	if !disable && (data["namespace"] != namespace || data["status"] == "disabled") {
		return nil, &BackendError{Status: 400}
	}
	if !disable && data["status"] == "ready" && number(data["expires_at"]) > float64(time.Now().Unix()) {
		return data, nil
	}
	updates := map[string]any{
		"status": "disabled",
		"active": false,
	}
	if !disable {
		if strings.TrimSpace(reviewer) == "" || strings.TrimSpace(notes) == "" {
			return nil, &BackendError{Status: 400}
		}
		expiry := time.Now().Unix() + int64(ttl)
		updates = map[string]any{
			"status":       "ready",
			"active":       true,
			"expires_at":   expiry,
			"retain_until": math.Max(number(data["retain_until"]), float64(expiry)),
			"reviewer":     reviewer,
			"review_notes": notes,
		}
	}
	collection, id, err := s.parse(entry, "plans")
	if err != nil {
		return nil, err
	}
	values, err := q.TryValueMap(updates)
	if err != nil {
		return nil, err
	}
	_, err = s.client.SetPayload(ctx, &q.SetPayloadPoints{
		CollectionName: collection,
		Wait:           pointer(true),
		PointsSelector: q.NewPointsSelector(id),
		Payload:        values,
	})
	if err != nil {
		return nil, err
	}
	for key, value := range updates {
		data[key] = value
	}
	return data, nil
}

// Search returns the most similar ready plan. A nonempty intent adds an exact
// operator filter (Intent_Match); "other" and "" leave the filter disabled.
func (s *QdrantStore) Search(ctx context.Context, namespace, intent string, vector []float64, threshold float64, limit int) (map[string]any, error) {
	name := s.collection("plans", len(vector))
	exists, err := s.client.CollectionExists(ctx, name)
	if err != nil {
		return nil, err
	}
	miss := map[string]any{
		"status":    "miss",
		"candidate": nil,
	}
	if !exists {
		return miss, nil
	}
	points, err := s.client.Query(ctx, &q.QueryPoints{
		CollectionName: name,
		Query:          q.NewQuery(dense(vector)...),
		Limit:          pointer(uint64(limit)),
		ScoreThreshold: pointer(float32(threshold)),
		WithPayload:    q.NewWithPayload(true),
		Filter:         &q.Filter{Must: planConditions(namespace, intent, time.Now().Unix())},
	})
	if err != nil {
		return nil, err
	}
	for _, point := range points {
		data := payload(point.Payload)
		var proposal Proposal
		if unpack(data, &proposal) != nil || ValidateProposal(proposal) != nil {
			continue
		}
		return map[string]any{
			"status": "hit",
			"candidate": map[string]any{
				"id":         name + ":" + point.Id.GetUuid(),
				"similarity": point.Score,
				"request":    proposal.Request,
				"plan":       proposal.Plan,
				"intent":     data["intent"],
			},
		}, nil
	}
	return miss, nil
}

// planConditions lists the payload filters applied before vector ranking.
// A known request operator admits plans with the same operator and plans
// whose operator is unknown ("other" or absent); this mirrors
// agent.cache.intent.compatible used by the offline threshold experiment.
func planConditions(namespace, intent string, now int64) []*q.Condition {
	conditions := []*q.Condition{
		q.NewMatch("namespace", namespace),
		q.NewMatch("status", "ready"),
		q.NewMatchBool("active", true),
		after("expires_at", now),
	}
	if intent != "" && intent != UnknownIntent {
		conditions = append(conditions, q.NewFilterAsCondition(&q.Filter{Should: []*q.Condition{
			q.NewMatchKeywords("intent", intent, UnknownIntent),
			q.NewIsEmpty("intent"),
		}}))
	}
	return conditions
}

func (s *QdrantStore) Cleanup(ctx context.Context) error {
	for _, kind := range []string{"requests", "plans"} {
		collections, err := s.list(ctx, kind)
		if err != nil {
			return err
		}
		field := "expires_at"
		if kind == "plans" {
			field = "retain_until"
		}
		for _, name := range collections {
			_, err = s.client.Delete(ctx, &q.DeletePoints{
				CollectionName: name,
				Wait:           pointer(true),
				Points: q.NewPointsSelectorFilter(&q.Filter{
					Must: []*q.Condition{
						q.NewRange(field, &q.Range{
							Lte: pointer(float64(time.Now().Unix())),
						}),
					},
				}),
			})
			if err != nil {
				return err
			}
		}
	}
	return nil
}

func (s *QdrantStore) Drafts(ctx context.Context, limit int, cursor map[string]string) (map[string]any, error) {
	collections, err := s.list(ctx, "plans")
	if err != nil {
		return nil, err
	}
	if limit < 1 || limit > 64 {
		return nil, &BackendError{Status: 400}
	}
	start := 0
	if cursor != nil {
		start = sort.SearchStrings(collections, cursor["collection"])
		if start == len(collections) || collections[start] != cursor["collection"] {
			return nil, &BackendError{Status: 400}
		}
	}
	for index := start; index < len(collections); index++ {
		var offset *q.PointId
		if index == start && cursor["offset"] != "" {
			offset = q.NewID(cursor["offset"])
		}
		points, next, err := s.client.ScrollAndOffset(ctx, &q.ScrollPoints{
			CollectionName: collections[index],
			Offset:         offset,
			Limit:          pointer(uint32(limit)),
			WithPayload:    q.NewWithPayload(true),
			Filter: &q.Filter{
				Must: []*q.Condition{
					after("retain_until", time.Now().Unix()),
				},
			},
		})
		if err != nil {
			return nil, err
		}
		drafts := []map[string]any{}
		for _, point := range points {
			data := payload(point.Payload)
			data["id"] = collections[index] + ":" + point.Id.GetUuid()
			drafts = append(drafts, data)
		}
		var following any
		if next != nil {
			following = map[string]string{"collection": collections[index], "offset": next.GetUuid()}
		} else if index+1 < len(collections) {
			following = map[string]string{"collection": collections[index+1]}
		}
		if len(drafts) > 0 || following == nil {
			return map[string]any{
				"drafts":      drafts,
				"next_cursor": following,
			}, nil
		}
	}
	return map[string]any{
		"drafts":      []any{},
		"next_cursor": nil,
	}, nil
}

func (s *QdrantStore) Import(ctx context.Context, proposal Proposal, intent string, vector []float64, namespace string, ttl int) (string, error) {
	if err := ValidateProposal(proposal); err != nil {
		return "", err
	}
	vector, err := unit(vector)
	if err != nil {
		return "", err
	}
	collection, err := s.ensure(ctx, "plans", len(vector))
	if err != nil {
		return "", err
	}
	encoded, err := json.Marshal([]any{namespace, proposal.Request, proposal.Plan})
	if err != nil {
		return "", err
	}
	hash := sha256.Sum256(encoded)
	id := uuid.NewSHA1(uuid.NameSpaceURL, hash[:]).String()
	data, err := object(proposal)
	if err != nil {
		return "", err
	}
	data["namespace"] = namespace
	data["intent"] = intent
	data["status"] = "ready"
	data["active"] = true
	data["expires_at"] = time.Now().Unix() + int64(ttl)
	data["retain_until"] = data["expires_at"]
	if err = s.put(ctx, collection, id, vector, data); err != nil {
		return "", err
	}
	return collection + ":" + id, nil
}
