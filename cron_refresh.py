"""
Standalone Automated Ingestion Pipeline Worker.
Decoupled from code logic - reads sources dynamically from sources.json.
"""
import os
import json
from rag_engine import build_or_refresh_vector_store

CONFIG_FILE = "sources.json"

def load_sources_from_config():
    """
    Safely reads and extracts URL arrays from the local configuration file.
    """
    if not os.path.exists(CONFIG_FILE):
        print(f"⚠️ Warning: Configuration registry '{CONFIG_FILE}' not found.")
        # Fallback to an empty list so the script handles local data folder files instead of crashing
        return []
        
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            config_data = json.load(f)
            urls = config_data.get("tracked_urls", [])
            print(f"📂 Loaded {len(urls)} target URL(s) from sources configuration file.")
            return urls
    except Exception as e:
        print(f"❌ Error parsing {CONFIG_FILE}: {e}")
        return []

def execute_background_sync():
    print("⏳ Starting Scheduled Vector Database Sync Execution...")
    
    # 1. Dynamically load target sources from the JSON file
    target_urls = load_sources_from_config()
    
    # 2. Trigger the incremental upsert pipeline engine
    retriever = build_or_refresh_vector_store(web_urls=target_urls, is_scheduled=True)
    
    if retriever:
        print("✅ Background Refresh Engine cycle complete. Local vector database is fully synchronized.")
    else:
        print("❌ Sync cycle failed. Verify network layer settings or directory listings.")

if __name__ == "__main__":
    execute_background_sync()