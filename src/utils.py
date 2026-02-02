import time
import logging

logging.basicConfig(level=logging.INFO)

def retry(func, retries=3, delay=2):
    def wrapper(*args, **kwargs):
        for attempt in range(1, retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logging.warning(f"Attempt {attempt} failed: {e}")
                if attempt == retries:
                    raise
                time.sleep(delay)
    return wrapper