
import logging
import os
from datetime import datetime

# Generate a unique log filename using the current date and time.
LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"

# Create the complete path of the log file.
logs_path = os.path.join(
    os.getcwd(),
    "logs",
    LOG_FILE
)

# Create the logs directory if it does not exist.
os.makedirs(os.path.dirname(logs_path), exist_ok=True)

# Configure the logging system.
logging.basicConfig(
    filename=logs_path,
    format="%(asctime)s - %(lineno)d - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)

# Create the logger object used by other project components.
logger = logging.getLogger(__name__)
