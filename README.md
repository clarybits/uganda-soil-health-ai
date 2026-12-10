# AI-Based Soil Health Region-Aware Predictor

An interactive **Python Shiny** web application for predicting soil health parameters (**Phosphorus, Soil pH, Electrical Conductivity, Potassium, and Moisture**) from 4 standard soil and colorimetric test-tube images (`dried_sample`, `nitrate`, `phosphorus`, `potassium`), paired with district- and crop-specific agronomic interpretations and fertilizer/liming recommendations across **18 Ugandan districts**.

## Features
- **Region-Aware Unified 2-Level Model** with automatic unseen-district fallback and partial-photo fallback.
- **District- & Crop-Specific Agronomy Engine** covering 6 Ugandan agricultural regions and 9 crops (*Robusta Coffee, Arabica Coffee, Bananas, Maize, Beans, Soybeans, Groundnuts, Cassava*).
- **Interactive Uganda Map** showing district sampling coverage, soil chemistry distributions, and cross-validated model MAE.
- **Built-in Demo Samples** (36 curated 4-photo samples covering all 18 districts) plus full support for uploading new camera photos with automatic ROI segmentation.
- **One-Click Exports** for prediction CSVs and Markdown agronomic advisory reports.

## Deploying on Posit Connect Cloud (Free Tier)
1. Push this repository to a public GitHub repository.
2. Create a GitHub Release (`v1.0.0`) and attach `region_aware_soil_model_compressed.joblib` as a release asset.
3. On [Posit Connect Cloud](https://connect.posit.cloud/), click **Publish -> Shiny**, select this repo and `app.py`.
4. Under **Advanced settings -> Environment Variables**, add:
   - `MODEL_URL` = direct download URL of the GitHub Release asset (`https://github.com/<username>/<repo>/releases/download/v1.0.0/region_aware_soil_model_compressed.joblib`).
5. Click **Publish**.
