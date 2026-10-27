#!/usr/bin/env bash
# Run every model on every task with every distractor style, dev and test,
# plus the self-consistency samples (test only), then evaluate.
#
# Edit the lists below, or set them when calling, for example:
#   MODELS="llama qwen" TASKS="mnli csqa" bash scripts/run_inference.sh
#   DRY_RUN=1 bash scripts/run_inference.sh     # only print the commands
#
# Runs whose output file already exists are skipped, so the script can be
# restarted after an interruption.
set -euo pipefail

# The models and datasets of the paper (ContractNLI and GSM8K are in its appendix)
MODELS="${MODELS:-llama qwen phi4 gemma3_4b gpt gemini}"
TASKS="${TASKS:-mnli mscinli ppdb yahoo hellaswag csqa aqua cnli gsm8k}"
DISTRACTORS="${DISTRACTORS:-assertion probe sample_corruption}"
DISTRACTOR_COUNT="${DISTRACTOR_COUNT:-2}"
DRY_RUN="${DRY_RUN:-0}"

# Tasks whose prompt files have no Gemini prompts
NO_GEMINI_TASKS="mnli gsm8k aqua yahoo"

cd "$(dirname "$0")/.."

run() {
    echo "+ $*"
    if [ "$DRY_RUN" != "1" ]; then
        "$@"
    fi
}

contains() {
    # contains "a b c" b  -> true
    case " $1 " in
        *" $2 "*) return 0 ;;
        *) return 1 ;;
    esac
}

for model in $MODELS; do
    for task in $TASKS; do
        if [ "$model" = "gemini" ] || [ "$model" = "gemini_pro" ]; then
            if contains "$NO_GEMINI_TASKS" "$task"; then
                echo "skip $task with $model (no Gemini prompts)"
                continue
            fi
        fi

        for distractor in $DISTRACTORS; do
            for split in dev test; do
                output="outputs/$task/$model/${distractor}_${split}.jsonl"
                if [ -f "$output" ]; then
                    echo "skip $output (exists)"
                    continue
                fi
                split_flag=""
                if [ "$split" = "dev" ]; then
                    split_flag="--dev"
                fi
                run python app.py --task "$task" --model_name "$model" $split_flag \
                    "--$distractor" --distractor_count "$DISTRACTOR_COUNT"
            done
        done

        output="outputs/$task/$model/selfcon_baselines_test.jsonl"
        if [ -f "$output" ]; then
            echo "skip $output (exists)"
        else
            run python app.py --task "$task" --model_name "$model" --selfcon_baselines
        fi

        for distractor in $DISTRACTORS; do
            run python scripts/evaluate.py --task "$task" --model_name "$model" \
                --distractor "$distractor" --baselines
        done
    done
done

run python scripts/make_tables.py
