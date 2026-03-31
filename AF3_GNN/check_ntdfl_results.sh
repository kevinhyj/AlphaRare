#!/bin/bash
# Check if +NTD_FL prediction results are ready

RESULT_FILE="../Candidates_Prediction/ntdfl_predictions_5fold_ensemble.csv"
TRAINING_FILE="../Candidates_Prediction/ntdfl_training_samples_ranking.csv"

if [ -f "$RESULT_FILE" ]; then
    echo "✓ Prediction results found!"
    echo ""
    echo "File: $RESULT_FILE"
    wc -l "$RESULT_FILE"
    echo ""

    if [ -f "$TRAINING_FILE" ]; then
        echo "✓ Training samples ranking found!"
        echo ""
        echo "File: $TRAINING_FILE"
        cat "$TRAINING_FILE"
    fi
else
    echo "Prediction still running..."
    echo "Check log: ntdfl_seed42.log"
fi
