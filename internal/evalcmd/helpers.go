package evalcmd

import (
	"fmt"
	"os"
	"strings"

	"github.com/millken/deepai/pkg/agent"
	"github.com/millken/deepai/pkg/config"
	"github.com/millken/deepai/pkg/llm"
	"github.com/millken/deepai/pkg/models"
	"github.com/millken/deepai/pkg/tools"
	"github.com/spf13/cobra"
)

type Config = config.Config

func LoadConfig(path string) (Config, error) { return config.LoadConfig(path) }
func ConfigFile() string                     { return config.ConfigFile() }
func DBFile() string                         { return config.DBFile() }
func EnvFile() string                        { return config.EnvFile() }
func Home() string                           { return config.Home() }

func subagentMaxTokens() *int {
	n := agent.ResolveMaxOutputTokens()
	return &n
}

func mustRegisterTool(registry *tools.Registry, tool models.Tool) {
	if err := registry.Register(tool); err != nil {
		panic(fmt.Sprintf("register tool %s: %v", tool.Name, err))
	}
}

func runCodeEnabled() bool {
	v := strings.TrimSpace(os.Getenv("DEEPAI_RUN_CODE"))
	switch strings.ToLower(v) {
	case "", "0", "false", "no", "off":
		return false
	}
	return true
}

func resolveDefaultAlias(defs []llm.ModelDef, modelOverride, configModel string) string {
	for _, c := range []string{modelOverride, configModel} {
		c = strings.TrimSpace(c)
		if c == "" {
			continue
		}
		for _, d := range defs {
			if strings.EqualFold(d.Name, c) {
				return d.Name
			}
		}
		for _, d := range defs {
			if d.Model == c {
				return d.Name
			}
		}
	}
	if len(defs) > 0 {
		return defs[0].Name
	}
	return ""
}

// AddCommands attaches eval, analyze, and evolve subcommands to a root cobra command.
func AddCommands(root *cobra.Command) {
	addEval(root)
	addAnalyze(root)
	addEvolve(root)
}
