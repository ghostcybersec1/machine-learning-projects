# Machine Learning Projects

Projects in this portfolio live in their own GitHub repositories. Each project appears here as a Git submodule, so its code and CI/CD stay together.

| Project | Description |
| --- | --- |
| [TelcomCustomerChurn](https://github.com/ghostcybersec1/TelcomCustomerChurn) | XGBoost churn prediction with MLflow, FastAPI, Gradio, and Docker |

Clone the portfolio and its projects with:

```bash
git clone --recurse-submodules https://github.com/ghostcybersec1/machine-learning-projects.git
```

Add future projects as sibling submodules with their own README, dependencies, and workflows.

After pushing changes from `TelcomCustomerChurn/`, update this portfolio's pointer to that commit:

```bash
git add TelcomCustomerChurn
git commit -m "Update TelcomCustomerChurn"
git push
```
