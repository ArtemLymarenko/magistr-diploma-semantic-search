FROM golang:1.27 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY cmd ./cmd
COPY internal ./internal
RUN CGO_ENABLED=0 go build -trimpath -o /plan-builder ./cmd/plan-builder

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /plan-builder /plan-builder
WORKDIR /data
EXPOSE 8091
ENTRYPOINT ["/plan-builder", "-listen", "0.0.0.0:8091"]
