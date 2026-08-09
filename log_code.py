import logging
import os

def setup_logging(script_name):
    """
    Creates and returns a logger for the given script.
    """

    # Change this path to your desired logs folder
    log_dir = r"C:\\Users\\SivaPriya\\OneDrive\\Desktop\\AI-Powered Tele-com-Customer-Retention\\logs"

    # Create logs folder if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(script_name)
    logger.setLevel(logging.DEBUG)

    # Prevent duplicate handlers
    if not logger.handlers:
        log_file = os.path.join(log_dir, f"{script_name}.log")

        handler = logging.FileHandler(log_file, mode="w")

        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s"
        )

        handler.setFormatter(formatter)
        logger.addHandler(handler)

        logger.propagate = False

    return logger