import sys
import logging
import asyncio
import argparse
import time
import os
from pathlib import Path
from datetime import datetime
from crawler.crawl import crawl
from chunk_content import chunk_content
from summary import summarize_content
from summary.summarize_content import client, process_chunk_content
from crawl4ai.utils import perform_completion_with_backoff
from vectordb.upload import count_live_records, upload_chunks
from run_history import is_safe_to_replace, last_good_count, record_run
from crawler.config import CrawlerConfig

# A piped (non-tty) stdout is block-buffered by default — plain print()
# calls throughout this codebase could sit unflushed for 10+ minutes during
# a slow crawl, hiding real progress from whatever spawned this process
# (demo-setup pipes stdout straight into its own logger).
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Create logs directory if it doesn't exist
Path("logs").mkdir(exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(
            f'logs/orchestrator_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        ),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def format_time(seconds):
    """Format seconds into a human-readable time string."""
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)

    if hours > 0:
        return f"{int(hours)}h {int(minutes)}m {seconds:.2f}s"
    elif minutes > 0:
        return f"{int(minutes)}m {seconds:.2f}s"
    else:
        return f"{seconds:.2f}s"


async def main(dry_run=False, accept=False):
    """Main orchestrator function that runs crawler, chunking, summarization,
    and vector store upload in sequence."""
    try:
        # Start timing the entire process
        total_start_time = time.time()
        history_name = os.environ.get("CRAWLER_NAME", "manual")
        # The report should not list a failure that a retry fixed.
        is_last_attempt = os.environ.get("IS_LAST_ATTEMPT", "yes") == "yes"

        # Create configuration from environment variables
        config = CrawlerConfig.from_environment()

        # Override dry_run from command line if specified
        if dry_run:
            config.dry_run = True

        logger.info("Starting orchestration process...")
        logger.info(f"Using configuration with {len(config.start_urls)} start URLs")

        check_models(config)

        # Run crawler with configuration
        logger.info("Starting crawler...")
        crawl_start_time = time.time()
        crawling_results = await crawl(config)
        crawl_time = time.time() - crawl_start_time
        logger.info(
            f"Crawling completed with {len(crawling_results)} results "
            f"in {format_time(crawl_time)}"
        )

        # Run content chunking on the crawl results with configuration
        logger.info("Starting content chunking...")
        chunk_start_time = time.time()
        chunked_results = chunk_content(crawling_results, config)
        chunk_time = time.time() - chunk_start_time
        logger.info(
            f"Chunking completed with {len(chunked_results)} chunks "
            f"in {format_time(chunk_time)}"
        )

        # Run summarization with the chunk results and configuration
        logger.info("Starting content summarization...")
        summary_start_time = time.time()
        summarized_results = summarize_content(chunked_results, config)
        summary_time = time.time() - summary_start_time
        results_count = len(summarized_results)
        logger.info(
            f"Summarization completed with {results_count} results "
            f"in {format_time(summary_time)}"
        )

        if config.dry_run:
            # Save the summarized results instead of uploading to the vector store
            logger.info(f"Saving results to {config.output_dir} folder")
            save_start_time = time.time()
            save_results_to_folder(summarized_results, config.output_dir)
            save_time = time.time() - save_start_time
            logger.info(f"Results saved to folder in {format_time(save_time)}")
        else:
            upload_time = 0
            last_good = last_good_count(history_name)
            if last_good is None:
                last_good = count_live_records(config)

            should_upload = accept or is_safe_to_replace(results_count, last_good)

            if should_upload:
                upload_start_time = time.time()
                upload_chunks(summarized_results, config)
                upload_time = time.time() - upload_start_time
                logger.info(f"Upload completed in {format_time(upload_time)}")
                record_run(history_name, "ok", results_count)
            else:
                detail = f"last good run had {last_good}; old data kept"
                logger.warning(f"Only {results_count} chunks, {detail}")

                if is_last_attempt:
                    record_run(history_name, "held", results_count, detail)

                sys.exit(2)

        # Calculate and log the total execution time
        total_time = time.time() - total_start_time
        logger.info(
            f"Orchestration completed successfully in {format_time(total_time)}"
        )

        # Print timing summary
        logger.info("===== Performance Summary =====")
        logger.info(f"Crawling:      {format_time(crawl_time)}")
        logger.info(f"Chunking:      {format_time(chunk_time)}")
        logger.info(f"Summarization: {format_time(summary_time)}")
        if config.dry_run:
            logger.info(f"Saving:        {format_time(save_time)}")
        elif should_upload:
            logger.info(f"Upload:        {format_time(upload_time)}")
        else:
            logger.info("Upload:        Skipped")
        logger.info(f"Total time:    {format_time(total_time)}")
        logger.info("=============================")

    except Exception as e:
        # Calculate execution time even if there's an error
        total_time = time.time() - total_start_time
        logger.error(f"Orchestration failed after {format_time(total_time)}: {str(e)}")

        if not dry_run and is_last_attempt:
            record_run(history_name, "failed", 0, str(e)[:300])

        sys.exit(1)


def check_models(config):
    """Make one tiny call to each model, so a dead model stops the run at once."""
    process_chunk_content(
        "Open Monday to Friday.",
        client,
        config.summary_model_name,
        config.summary_temperature,
    )
    perform_completion_with_backoff(
        config.llm_provider,
        "Reply with OK.",
        os.environ.get("OPENAI_API_KEY"),
        extra_args={"extra_body": {"reasoning_effort": "none"}},
    )


def save_results_to_folder(results, output_dir="cleaned_output"):
    """Save the chunked results to a folder as simple text files.

    Args:
        results (list): List of processed chunk results
        output_dir (str): Directory to save results to
    """
    try:
        # Create the output directory if it doesn't exist
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        # Clear all existing files in the output directory
        logger.info(f"Clearing existing files in {output_dir}")
        existing_files = list(output_dir.glob("*.md"))
        if existing_files:
            for file in existing_files:
                try:
                    file.unlink()
                except Exception as e:
                    logger.warning(f"Failed to delete file {file}: {e}")
            logger.info(f"Removed {len(existing_files)} existing files")
        else:
            logger.info("No existing files found to clear")

        print(f"Saving {len(results)} chunks to {output_dir}")

        # Save each result as a simple text file
        for i, result in enumerate(results):
            # Get URL for filename
            page_path = getattr(result, "chunk_name", "unknown")
            page_path_part = (
                page_path.split("//")[-1].replace("/", "_").replace(":", "_")
            )

            # Create filename with index for uniqueness
            filename = f"{page_path_part}.md"
            file_path = output_dir / filename

            # Write the content to the file
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(result.markdown)

            logger.info(f"Saved chunk {i+1} to {file_path}")

    except Exception as e:
        logger.error(f"Error saving chunks to folder: {str(e)}")
        raise


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Run the web crawler orchestration process"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Save results to folder instead of uploading to the vector store",
    )
    parser.add_argument(
        "--config",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--accept",
        action="store_true",
        help="Upload even if far fewer chunks than last time (site really shrank)",
    )
    args = parser.parse_args()

    # Load config from file if specified
    config = None
    if args.config:
        try:
            config = CrawlerConfig.from_yaml(args.config)
            if args.dry_run:
                config.dry_run = True
        except Exception as e:
            logger.error(f"Error loading config file: {e}")
            sys.exit(1)

    asyncio.run(
        main(
            dry_run=args.dry_run if not config else config.dry_run,
            accept=args.accept,
        )
    )
