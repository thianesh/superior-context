
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.date import DateTrigger
from datetime import datetime
from typing import Optional, Dict, Any
import logging
from tools.api import api_call

# Initialize the scheduler
scheduler = AsyncIOScheduler()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def _scheduled_job(url: str, method: str, timeout: float, payload: Optional[Dict[str, Any]], headers: Optional[Dict[str, str]]):
    logger.info(f"Executing scheduled job: {method} {url}")
    result = await api_call(url, method, timeout, payload, headers)
    logger.info(f"Job result: {result}")

def start_scheduler():
    if not scheduler.running:
        scheduler.start()
        logger.info("Scheduler started.")

def schedule_api_call(
    url: str,
    run_date: str,
    method: str = "GET",
    timeout: float = 10.0,
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timezone: str = "UTC"
) -> str:
    """
    Schedules an API call at a specific time.

    Args:
        url: The URL to call.
        run_date: The date and time to run the call (ISO 8601 string, e.g., "2023-10-27T10:00:00").
        method: The HTTP method.
        timeout: The timeout in seconds.
        payload: The JSON payload.
        headers: Optional headers.
        timezone: The timezone for the run_date.

    Returns:
        A message indicating the job was scheduled.
    """
    try:
        # Check if run_date is a string and convert if needed, though apscheduler handles strings well if formatted correctly.
        # However, passing timezone explicitly to DateTrigger is better if run_date is naive.
        # For simplicity, we assume run_date string is parsable by apscheduler or we let the user provide a timezone aware string.
        # But the prompt asked for "given the time with timezone".
        
        # We'll use DateTrigger with the provided timezone.
        trigger = DateTrigger(run_date=run_date, timezone=timezone)
        
        job = scheduler.add_job(
            _scheduled_job,
            trigger=trigger,
            args=[url, method, timeout, payload, headers],
            name=f"API Call to {url}"
        )
        return f"Scheduled API call to {url} at {run_date} ({timezone}) with Job ID: {job.id}"
    except Exception as e:
        return f"Failed to schedule job: {str(e)}"
