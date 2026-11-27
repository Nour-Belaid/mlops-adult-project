"""deploy.py : déploiement Prefect, exécution tous les jours à 02:00 (heure de Tunis)."""

from prefect.client.schemas.schedules import CronSchedule

from pipeline import flow_all

if __name__ == "__main__":
    flow_all.serve(
        name="ml-pipeline-all",
        schedules=[CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis")],
        tags=["mlops", "full-pipeline"],
    )
