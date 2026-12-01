.PHONY: build test

build:
	mkdir -p bin
	go build -o ./bin/deepai-eval ./cmd/deepai-eval

test:
	go test ./...
