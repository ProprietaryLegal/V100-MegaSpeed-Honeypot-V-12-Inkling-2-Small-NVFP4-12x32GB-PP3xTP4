#!/usr/bin/env bash
# Local tests. The live HTTP check is scripts/check.sh after a real start.
source "$(dirname "$0")/env.sh"
# CPU checks must not take a context on the cards, including during collection.
export CUDA_VISIBLE_DEVICES=
"$PY" -m models.inkling2.build --tests inkling2_run inkling2_run_play inkling2_run_threads \
    inkling2_read_experts inkling2_store inkling2_store_books inkling2_store_played inkling2_store_played_watched inkling2_template_experts
m=models/inkling2/tests
tests=(
    "$m"/test_{house,house_core,house_plan,house_fits,house_own,house_ahead,house_recorded,house_bench}.py
    "$m"/test_{server_tokens,server_doors,server_playback,server_prompt}.py
    "$m"/test_{chunk_plan,chunk_runner,sampling,run,run_threads,engine_guesses,engine_relay}.py
    caching/tests/test_inkling2_store{,_budget}.py
)
out=$(mktemp "$INK/build/test.XXXXXXXX")
"$PY" -m pytest -q -p no:cacheprovider -W error::pytest.PytestUnhandledThreadExceptionWarning -rs --tb=short "${tests[@]}" | tee "$out"
if grep -qE '[0-9]+ skipped|no tests ran' "$out"; then
    echo "INCONCLUSIVE. A required check could not run. See $out." >&2
    exit 3
fi
