"""deploy.py : un déploiement par flow, `all` planifié chaque jour à 02:00."""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline import (
    flow_all,
    flow_clean,
    flow_code,
    flow_evaluate,
    flow_install,
    flow_train,
)

if __name__ == "__main__":
    daily = CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis")
    serve(
        flow_all.to_deployment(
            name="ml-pipeline-all", schedules=[daily], tags=["mlops", "full-pipeline"]
        ),
        flow_train.to_deployment(name="ml-pipeline-train", tags=["mlops", "training"]),
        flow_evaluate.to_deployment(
            name="ml-pipeline-evaluate", tags=["mlops", "evaluation"]
        ),
        flow_code.to_deployment(name="ml-pipeline-code", tags=["mlops", "code"]),
        flow_install.to_deployment(name="ml-pipeline-install", tags=["mlops", "setup"]),
        flow_clean.to_deployment(name="ml-pipeline-clean", tags=["mlops", "maintenance"]),
    )
