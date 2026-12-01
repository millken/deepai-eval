package main

import (
	"errors"
	"fmt"
	"log/slog"
	"os"

	"github.com/dnsoa/go/env"
	"github.com/millken/deepai-eval/internal/evalcmd"
	"github.com/spf13/cobra"
)

func main() {
	root := &cobra.Command{
		Use:          "deepai-eval",
		Short:        "Evaluation runner and session analyzer for deepai",
		SilenceUsage: true,
		PersistentPreRun: func(cmd *cobra.Command, args []string) {
			if err := env.Load(evalcmd.EnvFile()); err != nil && !errors.Is(err, os.ErrNotExist) {
				slog.Warn("failed to load .env", "path", evalcmd.EnvFile(), "err", err)
			}
		},
	}
	evalcmd.AddCommands(root)
	if err := root.Execute(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
