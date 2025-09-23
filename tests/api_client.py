"""
API client helper for testing the Docker container API endpoint directly.
This allows tests to run locally while testing the containerized API.
"""

import requests
import json
from typing import Dict, Any, List
import os


class TaiAPIClient:
    """Client for making HTTP requests to the Tai API running in Docker."""
    
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        })
    
    def chat(self, chat_id: str, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Send a chat request to the API endpoint.
        
        Args:
            chat_id: Unique identifier for the chat session
            messages: List of message objects with 'type' and 'content' fields
            
        Returns:
            API response as dictionary
            
        Raises:
            requests.RequestException: If the API request fails
            ValueError: If the response is not valid JSON
        """
        url = f"{self.base_url}/chat"
        payload = {
            "chat_id": chat_id,
            "messages": messages
        }
        
        try:
            # Use basic requests without session
            response = requests.post(url, json=payload, timeout=60, headers={
                'Content-Type': 'application/json',
                'Accept': 'application/json'
            })
            
            response.raise_for_status()
            return response.json()
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Could not connect to API at {url}. "
                "Make sure the Docker container is running with: docker compose up -d"
            )
        except requests.exceptions.Timeout:
            raise TimeoutError(f"API request timed out after 60 seconds")
        except requests.exceptions.HTTPError as e:
            raise requests.RequestException(
                f"API request failed with status {response.status_code}: {response.text}"
            )
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON response: {response.text}")


def build_chat_response_via_api(chat_id: str, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Drop-in replacement for build_chat_response that uses HTTP API instead of direct function call.
    
    This function has the same signature as the original build_chat_response but makes
    an HTTP request to the Docker container instead of calling the function directly.
    
    Args:
        chat_id: Unique identifier for the chat session
        messages: List of message objects with 'type' and 'content' fields
        
    Returns:
        API response as dictionary (without debug_info for cleaner test assertions)
    """
    client = TaiAPIClient()
    result = client.chat(chat_id, messages)
    
    # Remove debug_info to match the original function's behavior in non-debug mode
    if 'debug_info' in result:
        del result['debug_info']
    
    return result


# For backwards compatibility - can be imported as the original function name
build_chat_response = build_chat_response_via_api