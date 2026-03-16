# Semester Project: Green Trademark Classification with EUIPO Data

This project analyzes EUIPO trademark application data to classify whether an application is green or non-green. The notebook builds a full pipeline that merges textual product descriptions with applicant and geographic metadata, engineers text-based features such as word counts and semantic similarity to green reference terms, and evaluates multiple machine learning or deep learning classifiers. [file:4]

## Project Overview

The core task is to predict the binary target `EUIPO_green_dummy`, which indicates whether a trademark application is labeled as green. The data includes application-level descriptions, applicant identifiers, owner names, country information, and geographic coordinates, making the project a mix of text classification and structured-data analysis. [file:4]

The notebook also appears to compare several model outputs, including fields such as `green_probam1`, `green_predm1`, through `green_probam5`, `green_predm5`, along with an `green_LLM` field. This suggests an ensemble-style or multi-model comparison framework rather than a single-model experiment. [file:4]

## Data Sources

The notebook merges at least three kinds of information:

- Trademark application data with fields such as `ApplicationNumber`, `Nice`, and `full_description`. [file:4]
- Applicant metadata with fields such as `ApplicantIdentifier`, `owner_name_original`, `LATWGS84`, `LONGWGS84`, and `Country_EUIPO`. [file:4]
- Application-level labels and timing information including `Year`, `ApplicationDate`, and `EUIPO_green_dummy`. [file:4]

A merged example table contains columns such as:
- `ApplicationNumber`
- `full_description`
- `EUIPO_green_dummy`
- `ApplicantIdentifier`
- `owner_name_original`
- `Country_EUIPO`
- `LATWGS84`
- `LONGWGS84` [file:4]

## Data Preparation

The workflow shown in the notebook includes:
- Merging application descriptions with applicant metadata and labels. [file:4]
- Removing or handling missing descriptions, since some `full_description` entries are shown as `NaN`. [file:4]
- Aggregating or concatenating descriptions at the application level, producing long text fields for some applications. [file:4]
- Creating a `word_count` feature from the final text field. [file:4]

One displayed example shows a green application with a concatenated description and a `word_count` of 3748, which indicates that some records are formed by combining many Nice-class descriptions into one application-level document. [file:4]

## Exploratory Findings

The notebook displays country counts and examples from at least Germany and Spain. In one visible count output, Germany has 36,187 records and Spain has 21,107 records in the shown subset. [file:4]

A smaller class-balance sample later in the notebook shows:
- `EUIPO_green_dummy = 0`: 4,711
- `EUIPO_green_dummy = 1`: 289 [file:4]

This indicates a strongly imbalanced classification problem, which is important for model choice and evaluation. [file:4]

## Green Similarity Features

A key feature engineering step computes semantic similarity against green reference concepts. The notebook includes fields such as:
- `green_similarity_score`
- `best_matching_green_ref`
- `weighted_similarity` [file:4]

Examples of reference concepts shown in the notebook include:
- `electric motors`
- `renewable energy`
- `solar panels`
- `sustainable forestry`
- `wind turbines`
- `electric vehicles`
- `recycled materials`
- `waste reduction`
- `air purification`
- `lightweight materials` [file:4]

The notebook also reports average similarity by label, where the mean `green_similarity_score` is about 0.267856 for non-green cases and 0.384621 for green cases. This suggests that similarity-based features have predictive value, even if they are not sufficient on their own. [file:4]

## Modeling

The notebook appears to train and compare several different models, as indicated by repeated prediction columns:
- `green_probam1`, `green_predm1`
- `green_probam2`, `green_predm2`
- `green_probam3`, `green_predm3`
- `green_probam4`, `green_predm4`
- `green_probam5`, `green_predm5` [file:4]

It also includes a field called `green_LLM`, suggesting that one model or benchmark may rely on an LLM-based green classification output. [file:4]

A prediction count shown for one model gives:
- `predicted_green = 0`: 940
- `predicted_green = 1`: 60 [file:4]

This indicates the notebook evaluates model predictions on a smaller analysis subset, likely for comparison or validation. [file:4]

## Training

The notebook includes training-loss logs for at least one or more iterative models. Visible outputs show examples such as:
- Step 1: 0.451100
- Step 50: 0.095700
- Step 100: 0.000900 [file:4]

Additional training logs show loss continuing to near-zero values by later steps such as 150, 200, 250, and 300 in another run. This suggests the project includes neural or gradient-based models rather than only classical machine learning baselines. [file:4]

## Requirements

The visible notebook excerpt clearly shows a substantial data processing and modeling pipeline, but the import section is not fully visible in the extracted preview. A reasonable starting environment would include:

- `pandas`
- `numpy`
- `scikit-learn`
- `jupyter` [file:4]

If the notebook uses neural models or embeddings in hidden sections, you may also need:

```bash
pip install torch transformers sentence-transformers
