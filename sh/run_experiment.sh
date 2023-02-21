#!/bin/bash

START_TIME=$(date +%s)

# Setting experiment
EXPERIMENTS_DIR="${PWD}/../experiments"

DATE="$(date +"%d-%m-%Y")"
TIME="$(date +"%R")"
EXPERIMENT_NAME="experiment-${DATE}-${TIME}"

EXPERIMENT_DIR="${EXPERIMENTS_DIR}/${EXPERIMENT_NAME}"

# Check if experiment directory exists
if ! [ -d "${EXPERIMENTS_DIR}" ]
then
    mkdir $EXPERIMENTS_DIR
fi

# Check if experiment exists
if [ -d "${EXPERIMENT_DIR}" ]
then
    # Create experiment directory
    echo "Experiment $EXPERIMENT_DIR exists!"
    exit
else
    mkdir $EXPERIMENT_DIR
fi


echo "Total time elapsed: $(date -ud "@$(($(date +%s) - $START_TIME))" +%T) (HH:MM:SS)" > $RESULTS_DIR/time.txt


# Copy results to experiment directory
cp -r $RESULTS_DIR $EXPERIMENT_DIR
cp -r $MODEL_CP_DIR $EXPERIMENT_DIR
cp -r $QUANTUM_DATA_DIR $EXPERIMENT_DIR

echo  "Finished experiment!!"
