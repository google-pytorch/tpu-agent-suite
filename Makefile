.PHONY: help build build-experimental build-train install-plugin verify-experimental verify-train dist archives verify validate-kb lint coverage coverage-html coverage-diff test test-all test-framework test-package test-knowledge-base test-troubleshoot test-scripts test-e2e clean

PYTHON ?= python3
COVERAGE_RC := .coveragerc
DIFF_BASE ?= origin/main
KB_BASE ?=
DIFF_COVERAGE_MIN ?= 80
# Second manifest in package/: tpu-agent-suite-experimental, a complete package for
# testing that releases everything tpu-agent-suite does plus the vLLM
# optimization skills. Install one of the two packages in a workspace, not both.
EXPERIMENTAL_MANIFEST := package.experimental.json
EXPERIMENTAL_NAME := tpu-agent-suite-experimental
TRAIN_MANIFEST := package.train.json
TRAIN_NAME := tpu-agent-suite-train

help:
	@echo "Usage: make <target>"
	@echo ""
	@echo "Primary targets:"
	@echo "  build           Build distributions for all target harnesses (dist/)"
	@echo "  install-plugin  Build and install native plugin (optional HARNESS=claude-code|antigravity|codex)"
	@echo "  build-experimental  Build $(EXPERIMENTAL_NAME) from $(EXPERIMENTAL_MANIFEST) (dist/)"
	@echo "  build-train         Build $(TRAIN_NAME) from $(TRAIN_MANIFEST) (dist/)"
	@echo "  archives        Create standalone .tar.gz release archives (dist/archives/)"
	@echo "  verify          Gate: manifest, graph, schemas, enforced content checks, knowledge base"
	@echo "  verify-experimental Gate: the same package checks for $(EXPERIMENTAL_MANIFEST)"
	@echo "  verify-train        Gate: the same package checks for $(TRAIN_MANIFEST)"
	@echo "  validate-kb     Knowledge base index/log integrity (KB_BASE=origin/main also requires a log entry for changes since that ref)"
	@echo "  lint            Report content problems not covered by verify"
	@echo "  test            Run framework, package and tpu-knowledge-base test suites"
	@echo "  test-all        Also run the bundled companion *_test.py suites"
	@echo "  coverage        Measure framework coverage and enforce the floor"
	@echo "  clean           Remove build artifacts and caches"
	@echo ""
	@echo "Granular test targets:"
	@echo "  test-framework      Run framework unit tests only"
	@echo "  test-package        Run package translation, parity, and lint tests only"
	@echo "  test-knowledge-base Run the tpu-knowledge-base index resolve and search tests only"
	@echo "  test-scripts        Run companion *_test.py suites (local only; needs extra deps)"
	@echo "  test-e2e            Run live harness CLI tests (needs claude/agy/codex on PATH)"
	@echo ""
	@echo "Coverage targets (need: pip install coverage diff-cover):"
	@echo "  coverage-html   Coverage plus a browsable HTML report"
	@echo "  coverage-diff   Coverage of lines changed vs $(DIFF_BASE)"

verify: validate-kb
	$(PYTHON) framework/compiler.py verify package

verify-experimental:
	$(PYTHON) framework/compiler.py verify package --manifest $(EXPERIMENTAL_MANIFEST)

verify-train:
	$(PYTHON) framework/compiler.py verify package --manifest $(TRAIN_MANIFEST)

validate-kb:
	$(PYTHON) package/data/knowledgebase/scripts/validate_kb.py $(if $(KB_BASE),--base $(KB_BASE),)

build:
	$(PYTHON) framework/compiler.py translate package --harness claude-code --output dist/claude-code/tpu-agent-suite
	$(PYTHON) framework/compiler.py translate package --harness codex --output dist/codex/tpu-agent-suite
	$(PYTHON) framework/compiler.py translate package --harness antigravity --output dist/antigravity/tpu-agent-suite

build-experimental:
	$(PYTHON) framework/compiler.py translate package --manifest $(EXPERIMENTAL_MANIFEST) --harness claude-code --output dist/claude-code/$(EXPERIMENTAL_NAME)
	$(PYTHON) framework/compiler.py translate package --manifest $(EXPERIMENTAL_MANIFEST) --harness codex --output dist/codex/$(EXPERIMENTAL_NAME)
	$(PYTHON) framework/compiler.py translate package --manifest $(EXPERIMENTAL_MANIFEST) --harness antigravity --output dist/antigravity/$(EXPERIMENTAL_NAME)

build-train:
	$(PYTHON) framework/compiler.py translate package --manifest $(TRAIN_MANIFEST) --harness claude-code --output dist/claude-code/$(TRAIN_NAME)
	$(PYTHON) framework/compiler.py translate package --manifest $(TRAIN_MANIFEST) --harness codex --output dist/codex/$(TRAIN_NAME)
	$(PYTHON) framework/compiler.py translate package --manifest $(TRAIN_MANIFEST) --harness antigravity --output dist/antigravity/$(TRAIN_NAME)

dist: build

install-plugin:
	@$(PYTHON) -c '\
import subprocess, sys; \
from framework import installer; \
req = "$(HARNESS)".strip(); \
targets = [req] if req else (installer.detect_installed_plugin_harnesses() or list(installer.PLUGIN_HARNESSES)); \
[subprocess.check_call([sys.executable, "framework/installer.py", "install-plugin", ".", "--harness", h]) for h in targets]'

archives: build
	@rm -rf dist/archives
	$(PYTHON) framework/compiler.py archive --dist-dir dist --output dist/archives


# Exits non-zero when findings exist, like any linter. These checks are
# advisory: keep `lint` out of the *required* status checks rather than
# muting it, so findings stay visible without blocking a merge.
lint:
	$(PYTHON) framework/compiler.py lint package

# Coverage is deliberately NOT part of `make test` since coverage is not necessarily
# testing functionality.

coverage:
	@rm -f .coverage
	-@$(PYTHON) -m coverage run --rcfile=$(COVERAGE_RC) -m unittest discover -s framework/tests -t .
	-@$(PYTHON) -m coverage run --rcfile=$(COVERAGE_RC) --append -m unittest discover -s package/tests
	@$(PYTHON) -m coverage report --rcfile=$(COVERAGE_RC)

coverage-html: coverage
	@$(PYTHON) -m coverage html --rcfile=$(COVERAGE_RC)
	@echo "open htmlcov/index.html"

# Coverage of the lines this branch changed, ignoring untouched legacy code.
# Needs full git history: a shallow clone cannot diff against main.
coverage-diff:
	@rm -f .coverage coverage.xml
	-@$(PYTHON) -m coverage run --rcfile=$(COVERAGE_RC) -m unittest discover -s framework/tests -t .
	-@$(PYTHON) -m coverage run --rcfile=$(COVERAGE_RC) --append -m unittest discover -s package/tests
	@$(PYTHON) -m coverage xml --rcfile=$(COVERAGE_RC)
	@$(PYTHON) -m diff_cover.diff_cover_tool coverage.xml \
		--compare-branch=$(DIFF_BASE) --fail-under=$(DIFF_COVERAGE_MIN)

test-framework:
	$(PYTHON) -m unittest discover -s framework/tests -t . -v

test-package:
	$(PYTHON) -m unittest discover -s package/tests -v

# The tpu-knowledge-base companion suites, which need only the standard library.
# `test-package` does not find them: they are named *_test.py, in a directory
# that is not an importable package.
test-knowledge-base:
	$(PYTHON) package/tests/tpu-knowledge-base/run_parallel.py -v

# The tpu-workload-troubleshooting companion suites; `test-package` skips them
# because the directory is hyphenated without `__init__.py` and uses `*_test.py`.
test-troubleshoot:
	$(PYTHON) -m unittest discover -s package/tests/tpu-workload-troubleshooting -p "*_test.py" -v

# Scoped to the suites that need only the standard library. Harbor is not a CI
# dependency, so discovering the whole directory errors on collection rather
# than skipping. Install harbor and run the directory directly to get those as well.
test-eval:
	$(PYTHON) -m unittest discover -s eval/tests/verifiers -t . -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_antigravity_session_supervisor.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_attention_analyze.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_claude_session_supervisor.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_ici_mesh_portfolio_verifier.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_invoked_subagent.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_subagent_registration.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_golden_config_pickup.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_schema_compliance.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_cpu_batch_verifier.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_flag_optimization_suite.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_moe_dcp_guardrails_verifier.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_serving_hillclimb_disagg_gates_verifier.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_unit_eval_checks.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_onboard_hillclimb_suite.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_onboard_sglang_suite.py" -v
	$(PYTHON) -m unittest discover -s eval/verifiers/onboard_hillclimb -p "*_test.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_job_naming.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_kb_blackout.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_knowledge_base_datasets.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_installer_staging.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_staging.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_kb_blackout_leak_probe.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_underspecified_prompts.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_orchestration_routing.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_stub_specialists.py" -v
	$(PYTHON) -m unittest discover -s eval/tests -p "test_run_optional.py" -v
	$(PYTHON) -m unittest discover -s eval/tests/suite_to_harbor -t . -v


# Live harness CLI tests. Each test skips itself when its binary is absent,
# so this is safe to run with only some harnesses installed -- but a run
# that skips everything still exits 0, so check the skip count before
# trusting a green result.
test-e2e:
	RUN_HARNESS_CLI_E2E=1 $(PYTHON) -m unittest framework.tests.test_hooks_e2e -v

test-scripts:
	@fail=0; for f in $$(find package -name '*_test.py' | sort); do \
		printf '=== %s\n' "$$f"; \
		( cd "$$(dirname $$f)" && $(PYTHON) "$$(basename $$f)" ) || fail=1; \
	done; \
	printf '=== package/scripts/workload-microbenchmark/tests\n'; \
	$(PYTHON) -m unittest discover -s package/scripts/workload-microbenchmark/tests -p 'test_*.py' || fail=1; \
	printf '=== package/scripts/workload-microbenchmark/generic/tests\n'; \
	$(PYTHON) -m unittest discover -s package/scripts/workload-microbenchmark/generic/tests -p 'test_*.py' || fail=1; \
	exit $$fail

test: test-framework test-package test-knowledge-base test-troubleshoot

test-all: test test-scripts

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	rm -rf dist/ htmlcov/
	rm -f .coverage coverage.xml
	# inference_test.py writes deployments.json into its cwd
	find . -name deployments.json -path '*/scripts/*' -delete
	rm -f deployments.json
