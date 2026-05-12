# utils/logger.py
import logging
import sys

def setup_logger(name: str = "drone_system") -> logging.Logger:
    """Setup and return a logger"""
    logger = logging.Logger(name)
    logger.setLevel(logging.INFO)
    
    # Console handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    handler.setFormatter(formatter)
    
    logger.addHandler(handler)
    
    return logger

# Default logger
logger = setup_logger()