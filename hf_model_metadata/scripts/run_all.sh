#!/bin/bash
# Collect ko/ja/zh/en metadata from language-ranked seed IDs only.
# Usage: bash scripts/run_all.sh [--max-pages N] [--skip-stage1]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

ARGS=("$@")

echo "============================================"
echo " HuggingFace Model Metadata Collection"
echo " Languages: ko, ja, zh, en"
echo " Args: ${ARGS[*]:-none}"
echo "============================================"

for lang in ko ja zh en; do
    echo ""
    echo "============================================"
    echo " Starting: ${lang}"
    echo " $(date)"
    echo "============================================"

    python model_metadata_scraping.py --lang "$lang" "${ARGS[@]}"

    echo ""
    echo " Done: ${lang} ($(date))"
    echo "============================================"
done

echo ""
echo "============================================"
echo " All languages complete!"
echo " $(date)"
echo "============================================"

# Summary
echo ""
echo "Output files:"
for lang in ko ja zh en; do
    if [ -f "model_meta_${lang}.jsonl" ]; then
        count=$(wc -l < "model_meta_${lang}.jsonl")
        errors=$(grep -c '"_error": true' "model_meta_${lang}.jsonl" 2>/dev/null || echo 0)
        echo "  model_meta_${lang}.jsonl: ${count} records (${errors} errors)"
    fi
done
