package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"semantic-cache/plan-builder/internal/builder"

	"github.com/qdrant/go-client/qdrant"
)

func run() error {
	addr := flag.String("listen", "127.0.0.1:8091", "HTTP address")
	backendURL := flag.String("backend", "http://127.0.0.1:8092", "Python bridge address")
	interval := flag.Duration("interval", time.Minute, "cycle interval; 0 for manual cycles")
	threshold := flag.Float64("threshold", .9, "grouping cosine threshold")
	minimum := flag.Int("min-members", 3, "minimum members per group")
	batch := flag.Int("batch", 32, "maximum anchors per cycle")
	groups := flag.Int("groups", 4, "maximum generation groups per cycle")
	attempts := flag.Int("attempts", 3, "maximum attempts for the same group")
	retention := flag.Int("retention-seconds", 7*86400, "request and draft retention")
	retry := flag.Int("retry-seconds", 60, "pause after an attempt")
	qdrantHost := flag.String("qdrant-host", "127.0.0.1", "Qdrant host")
	qdrantPort := flag.Int("qdrant-port", 6334, "Qdrant gRPC port")
	prefix := flag.String("collection-prefix", "semantic_cache", "Qdrant collection prefix")
	embeddingModel := flag.String("embedding-model", "text-embedding-3-large", "Model used by the Python component")
	planTTL := flag.Int("plan-ttl-seconds", 86400, "Approved plan lifetime")
	autoPublish := flag.Bool("auto-publish", true, "publish validated drafts without manual review")
	flag.Parse()

	token := os.Getenv("PLAN_BUILDER_TOKEN")
	if len(token) < 16 {
		return errors.New("PLAN_BUILDER_TOKEN must contain at least 16 characters")
	}
	if *interval < 0 {
		return errors.New("negative cycle interval")
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	models := &builder.HTTPBackend{
		URL:   *backendURL,
		Token: token,
		Client: &http.Client{
			Timeout: 120 * time.Second,
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
	}

	client, err := qdrant.NewClient(&qdrant.Config{
		Host:   *qdrantHost,
		Port:   *qdrantPort,
		APIKey: os.Getenv("QDRANT_API_KEY"),
		UseTLS: os.Getenv("QDRANT_TLS") == "true",
	})
	if err != nil {
		return err
	}
	defer client.Close()

	store, err := builder.NewQdrantStore(client, *prefix, *embeddingModel)
	if err != nil {
		return err
	}
	if *planTTL < 1 {
		return errors.New("positive plan lifetime required")
	}
	backend := &builder.DirectBackend{Models: models, Store: store, PlanTTL: *planTTL}

	b, err := builder.New(backend, builder.Config{
		Threshold:        *threshold,
		Minimum:          *minimum,
		Batch:            *batch,
		Groups:           *groups,
		Attempts:         *attempts,
		RetentionSeconds: *retention,
		RetrySeconds:     *retry,
		GroupTimeout:     3 * time.Minute,
		AutoPublish:      *autoPublish,
	})
	if err != nil {
		return err
	}

	workerDone := make(chan struct{})
	go func() {
		defer close(workerDone)
		b.Run(ctx, *interval)
	}()

	server := &http.Server{
		Addr:              *addr,
		Handler:           builder.Handler(b, token),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      65 * time.Second,
		IdleTimeout:       30 * time.Second,
	}
	done := make(chan error, 1)
	go func() {
		slog.Info("plan builder listening", "address", *addr)
		done <- server.ListenAndServe()
	}()

	select {
	case err = <-done:
		stop()
	case <-ctx.Done():
		shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		err = server.Shutdown(shutdown)
		cancel()
		if err != nil {
			_ = server.Close()
		}
	}

	stop()
	<-workerDone
	models.Client.CloseIdleConnections()

	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

func main() {
	if err := run(); err != nil {
		slog.Error("builder stopped", "error", err)
		os.Exit(1)
	}
}
