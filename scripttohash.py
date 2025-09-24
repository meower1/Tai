import asyncio
import aiohttp
import pandas as pd
import time
import json
import os
from typing import List, Optional, Tuple, Dict, Any
import logging
from datetime import datetime
import imagehash
from PIL import Image
from io import BytesIO

# Configure logging
def setup_logging(log_file: str = "image_processor.log"):
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

class CheckpointManager:
    """Manages checkpoints for resuming failed processes"""
    
    def __init__(self, checkpoint_file: str = "processing_checkpoint.json"):
        self.checkpoint_file = checkpoint_file
        self.processed_indices = set()
        self.results = {}
        self.stats = {
            'total_processed': 0,
            'successful': 0,
            'failed': 0,
            'last_checkpoint': None,
            'start_time': None,
            'processing_batches': []
        }
        self.load_checkpoint()
    
    def load_checkpoint(self):
        """Load existing checkpoint if available"""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.processed_indices = set(data.get('processed_indices', []))
                    self.results = data.get('results', {})
                    self.stats = data.get('stats', self.stats)
                logger.info(f"Loaded checkpoint: {len(self.processed_indices)} items already processed")
            except Exception as e:
                logger.warning(f"Could not load checkpoint: {e}")
    
    def save_checkpoint(self):
        """Save current progress to checkpoint file"""
        try:
            checkpoint_data = {
                'processed_indices': list(self.processed_indices),
                'results': self.results,
                'stats': self.stats,
                'timestamp': datetime.now().isoformat()
            }
            
            # Create backup of existing checkpoint
            if os.path.exists(self.checkpoint_file):
                backup_file = f"{self.checkpoint_file}.backup"
                os.rename(self.checkpoint_file, backup_file)
            
            with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
            
            self.stats['last_checkpoint'] = datetime.now().isoformat()
            
            # Remove backup if save was successful
            backup_file = f"{self.checkpoint_file}.backup"
            if os.path.exists(backup_file):
                os.remove(backup_file)
                
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")
            # Restore backup if save failed
            backup_file = f"{self.checkpoint_file}.backup"
            if os.path.exists(backup_file):
                os.rename(backup_file, self.checkpoint_file)
    
    def update_result(self, index: int, url: str, phash: Optional[str]):
        """Update result for a specific index"""
        self.processed_indices.add(index)
        self.results[str(index)] = {
            'url': url,
            'phash': phash,
            'processed_at': datetime.now().isoformat()
        }
        
        self.stats['total_processed'] += 1
        if phash is not None:
            self.stats['successful'] += 1
        else:
            self.stats['failed'] += 1
    
    def is_processed(self, index: int) -> bool:
        """Check if index has been processed"""
        return index in self.processed_indices
    
    def get_result(self, index: int) -> Optional[str]:
        """Get result for specific index"""
        result = self.results.get(str(index))
        return result['phash'] if result else None
    
    def get_remaining_indices(self, total_count: int) -> List[int]:
        """Get list of indices that still need processing"""
        all_indices = set(range(total_count))
        remaining = all_indices - self.processed_indices
        return sorted(list(remaining))
    
    def log_progress(self, batch_size: int = 100):
        """Log progress every batch_size successful processes"""
        if self.stats['successful'] > 0 and self.stats['successful'] % batch_size == 0:
            success_rate = (self.stats['successful'] / self.stats['total_processed']) * 100
            elapsed_time = time.time() - (self.stats.get('start_time', time.time()))
            
            progress_msg = (
                f"Progress Update: {self.stats['successful']} successful hashes completed "
                f"({self.stats['total_processed']} total processed, "
                f"{success_rate:.1f}% success rate, "
                f"{elapsed_time:.0f}s elapsed)"
            )
            
            logger.info(progress_msg)
            
            # Log batch completion
            self.stats['processing_batches'].append({
                'batch_number': len(self.stats['processing_batches']) + 1,
                'successful_count': self.stats['successful'],
                'total_processed': self.stats['total_processed'],
                'success_rate': success_rate,
                'timestamp': datetime.now().isoformat(),
                'elapsed_time': elapsed_time
            })
    
    def cleanup(self):
        """Clean up checkpoint file after successful completion"""
        if os.path.exists(self.checkpoint_file):
            try:
                os.remove(self.checkpoint_file)
                logger.info("Checkpoint file cleaned up after successful completion")
            except Exception as e:
                logger.warning(f"Could not remove checkpoint file: {e}")

class ImageProcessor:
    def __init__(self, max_concurrent=100, timeout=10, chunk_size=200, 
                 checkpoint_file="processing_checkpoint.json", retry_attempts=3):
        self.max_concurrent = max_concurrent
        self.timeout = timeout
        self.chunk_size = chunk_size
        self.retry_attempts = retry_attempts
        self.checkpoint_manager = CheckpointManager(checkpoint_file)
        
    async def fetch_and_hash_image_with_retry(self, session: aiohttp.ClientSession, 
                                            url: str, index: int, semaphore: asyncio.Semaphore, max_retries: int = 3) -> Optional[str]:
        """Fetch image and compute perceptual hash with retry logic"""
        
        # Check if already processed
        if self.checkpoint_manager.is_processed(index):
            return self.checkpoint_manager.get_result(index)
        
        async with semaphore:  # Limit concurrent requests
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    async with session.get(url, timeout=self.timeout) as resp:
                        if resp.status != 200:
                            last_exception = f"HTTP {resp.status}"
                            continue
                        
                        # Read image data
                        image_data = await resp.read()
                        
                        # Convert to PIL Image and compute pHash
                        try:
                            image = Image.open(BytesIO(image_data))
                            # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
                            if image.mode == 'P' and "transparency" in image.info:
                                image = image.convert("RGBA")
                            elif image.mode != 'RGB':
                                image = image.convert('RGB')
                            
                            # Compute perceptual hash
                            phash = imagehash.phash(image)
                            phash_str = str(phash)
                            
                            # Update checkpoint
                            self.checkpoint_manager.update_result(index, url, phash_str)
                            self.checkpoint_manager.log_progress(100)  # Log every 100 successful
                            
                            return phash_str
                        
                        except Exception as img_error:
                            last_exception = f"Image processing error: {img_error}"
                            logger.debug(f"Attempt {attempt + 1}: Failed to process image from {url}: {img_error}")
                            
                except Exception as e:
                    last_exception = f"Network error: {e}"
                    logger.debug(f"Attempt {attempt + 1}: Failed to fetch {url}: {e}")
                
                # Wait before retry (exponential backoff)
                if attempt < max_retries - 1:
                    wait_time = (2 ** attempt) * 0.5  # 0.5s, 1s, 2s
                    await asyncio.sleep(wait_time)
            
            # All retries failed
            logger.warning(f"Failed to process {url} after {max_retries} attempts. Last error: {last_exception}")
            self.checkpoint_manager.update_result(index, url, None)
            return None

    async def process_urls_batch(self, urls_with_indices: List[Tuple[int, str]]) -> List[Optional[str]]:
        """Process a batch of URLs with their indices"""
        # Create semaphore in this event loop
        semaphore = asyncio.Semaphore(self.max_concurrent)
        
        connector = aiohttp.TCPConnector(
            limit=self.max_concurrent,
            limit_per_host=20,  # Prevent overwhelming single hosts
            ttl_dns_cache=300,   # Cache DNS for 5 minutes
            use_dns_cache=True,
        )
        
        timeout = aiohttp.ClientTimeout(total=self.timeout * 2)  # Increase timeout for retries
        
        try:
            async with aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                headers={'User-Agent': 'ImageProcessor/2.0'}
            ) as session:
                tasks = [
                    self.fetch_and_hash_image_with_retry(session, url, idx, semaphore, self.retry_attempts) 
                    for idx, url in urls_with_indices
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                # Handle exceptions in results
                processed_results = []
                for i, result in enumerate(results):
                    if isinstance(result, Exception):
                        logger.error(f"Exception for URL {urls_with_indices[i][1]}: {result}")
                        processed_results.append(None)
                    else:
                        processed_results.append(result)
                
                return processed_results
                
        except Exception as e:
            logger.error(f"Session error in batch processing: {e}")
            return [None] * len(urls_with_indices)

    def process_dataframe(self, df: pd.DataFrame, save_frequency: int = 500) -> pd.DataFrame:
        """Process entire dataframe efficiently with resumable progress"""
        if df.empty:
            return df.copy()
        
        # Validate required columns
        if 'image_url' not in df.columns:
            raise ValueError("DataFrame must contain 'image_url' column")
        
        # Initialize start time in stats if not set
        if self.checkpoint_manager.stats.get('start_time') is None:
            self.checkpoint_manager.stats['start_time'] = time.time()
        
        total_count = len(df)
        remaining_indices = self.checkpoint_manager.get_remaining_indices(total_count)
        
        logger.info(f"Total records: {total_count}")
        logger.info(f"Already processed: {len(self.checkpoint_manager.processed_indices)}")
        logger.info(f"Remaining to process: {len(remaining_indices)}")
        
        if not remaining_indices:
            logger.info("All records already processed!")
        else:
            # Process remaining URLs in chunks
            for i in range(0, len(remaining_indices), self.chunk_size):
                chunk_indices = remaining_indices[i:i + self.chunk_size]
                urls_with_indices = [(idx, df.iloc[idx]['image_url']) for idx in chunk_indices]
                
                logger.info(f"Processing chunk {i//self.chunk_size + 1}/{(len(remaining_indices)-1)//self.chunk_size + 1} "
                           f"({len(chunk_indices)} URLs)")
                
                try:
                    # Process chunk
                    chunk_results = asyncio.run(self.process_urls_batch(urls_with_indices))
                    
                    # Save checkpoint periodically
                    if (i + self.chunk_size) % save_frequency < self.chunk_size:
                        self.checkpoint_manager.save_checkpoint()
                        logger.info(f"Checkpoint saved at {len(self.checkpoint_manager.processed_indices)} processed items")
                
                except Exception as e:
                    logger.error(f"Error processing chunk starting at index {i}: {e}")
                    self.checkpoint_manager.save_checkpoint()
                    raise
        
        # Final checkpoint save
        self.checkpoint_manager.save_checkpoint()
        
        # Create result dataframe with all results
        result_df = df.copy()
        hashes = [None] * len(df)
        
        for idx in range(len(df)):
            if self.checkpoint_manager.is_processed(idx):
                hashes[idx] = self.checkpoint_manager.get_result(idx)
        
        result_df['image_phash'] = hashes
        
        return result_df

def process_file(input_file: str, output_file: str, limit: Optional[int] = None,
                max_concurrent: int = 100, timeout: int = 10, 
                checkpoint_file: str = "processing_checkpoint.json",
                retry_attempts: int = 3) -> None:
    """
    Main function to process parquet/csv file with image URLs (with resume capability)
    
    Args:
        input_file: Path to input parquet or csv file
        output_file: Path to output file (.parquet or .csv)
        limit: Optional limit on number of rows to process
        max_concurrent: Maximum concurrent requests (default: 100)
        timeout: Request timeout in seconds (default: 10)
        checkpoint_file: Path to checkpoint file for resuming
        retry_attempts: Number of retry attempts for failed requests
    """
    
    # Read input file
    try:
        if input_file.endswith('.parquet'):
            df = pd.read_parquet(input_file)
        elif input_file.endswith('.csv'):
            df = pd.read_csv(input_file)
        else:
            raise ValueError("Input file must be .parquet or .csv")
    except Exception as e:
        logger.error(f"Error reading input file: {e}")
        return
    
    if limit:
        df = df.head(limit)
    
    logger.info(f"Starting processing of {len(df)} records...")
    start_time = time.time()
    
    # Process images with resumable capability
    processor = ImageProcessor(
        max_concurrent=max_concurrent,
        timeout=timeout,
        checkpoint_file=checkpoint_file,
        retry_attempts=retry_attempts
    )
    
    try:
        result_df = processor.process_dataframe(df)
        
        # Select output columns (keep all original columns plus image_phash)
        if 'random_key' in result_df.columns:
            output_cols = ['image_url', 'random_key', 'image_phash']
            result_df = result_df[output_cols]
        
        elapsed = time.time() - start_time
        
        # Count successful hashes
        successful_hashes = result_df['image_phash'].notna().sum()
        success_rate = (successful_hashes / len(result_df)) * 100
        
        # Final statistics
        final_stats = {
            'total_records': int(len(df)),
            'successful_hashes': int(successful_hashes),
            'failed_hashes': int(len(result_df) - successful_hashes),
            'success_rate': float(success_rate),
            'total_time': float(elapsed),
            'processing_batches': processor.checkpoint_manager.stats['processing_batches'],
            'completion_time': datetime.now().isoformat()
        }
        
        logger.info(f"Processing completed!")
        logger.info(f"Total records: {len(df)}")
        logger.info(f"Successful hashes: {successful_hashes}")
        logger.info(f"Failed hashes: {len(result_df) - successful_hashes}")
        logger.info(f"Success rate: {success_rate:.1f}%")
        logger.info(f"Total time: {elapsed:.2f} seconds")
        
        # Save final statistics
        stats_file = output_file.replace('.parquet', '_stats.json').replace('.csv', '_stats.json')
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(final_stats, f, indent=2, ensure_ascii=False)
        
        # Save result
        if output_file.endswith('.parquet'):
            result_df.to_parquet(output_file, index=False, engine='pyarrow')
        elif output_file.endswith('.csv'):
            result_df.to_csv(output_file, index=False)
        else:
            raise ValueError("Output file must be .parquet or .csv")
            
        logger.info(f"Results saved to {output_file}")
        logger.info(f"Statistics saved to {stats_file}")
        
        # Clean up checkpoint file after successful completion
        processor.checkpoint_manager.cleanup()
        
    except KeyboardInterrupt:
        logger.info("Process interrupted by user. Progress saved in checkpoint.")
        processor.checkpoint_manager.save_checkpoint()
        raise
    except Exception as e:
        logger.error(f"Error during processing: {e}")
        processor.checkpoint_manager.save_checkpoint()
        raise

def main():
    """Example usage"""
    input_file = "base_products.parquet"
    output_file = "base_products_HASH.parquet"
    checkpoint_file = "image_processing_checkpoint.json"
    limit = None # Process all records
    max_concurrent = 100
    timeout = 15
    retry_attempts = 3

    try:
        process_file(
            input_file=input_file,
            output_file=output_file,
            limit=limit,
            max_concurrent=max_concurrent,
            timeout=timeout,
            checkpoint_file=checkpoint_file,
            retry_attempts=retry_attempts
        )
    except KeyboardInterrupt:
        print("\nProcess interrupted. You can resume by running the script again.")
    except Exception as e:
        print(f"Error: {e}")
        print("Check the log file for details. You can resume by running the script again.")

if __name__ == "__main__":
    main()