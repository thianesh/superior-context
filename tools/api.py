
import httpx
from typing import Optional, Dict, Any

async def api_call(
    url: str,
    method: str = "GET",
    timeout: float = 10.0,
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """
    Makes an API call to the specified URL.

    Args:
        url: The URL to call.
        method: The HTTP method to use (GET, POST, PUT, DELETE, etc.).
        timeout: The timeout in seconds.
        payload: The JSON payload to send (for POST/PUT requests).
        headers: Optional headers to include in the request.

    Returns:
        A dictionary containing the status code, headers, and response data.
    """
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            response = await client.request(
                method=method,
                url=url,
                json=payload,
                headers=headers
            )
            
            try:
                data = response.json()
            except ValueError:
                data = response.text

            return {
                "status_code": response.status_code,
                "headers": dict(response.headers),
                "data": data,
                "error": None
            }
        except httpx.RequestError as exc:
            return {
                "status_code": 0,
                "headers": {},
                "data": None,
                "error": f"An error occurred while requesting {exc.request.url!r}: {exc}"
            }
        except httpx.HTTPStatusError as exc:
             return {
                "status_code": exc.response.status_code,
                "headers": dict(exc.response.headers),
                "data": exc.response.text,
                "error": f"Error response {exc.response.status_code} while requesting {exc.request.url!r}."
            }
