import httpx
from typing import Optional, Dict, Any

async def run_javascript_code(
    code: str,
    memory_limit_mb: int = 64,
    max_run_time_ms: int = 2000,
    allow_internet: bool = False,
    fs_access_folder: Optional[str] = None,
    fs_read: bool = False,
    fs_write: bool = False,
    function_name: Optional[str] = None,
    args: Optional[list] = None,
    call_stack: Optional[list] = None
) -> Dict[str, Any]:
    """
    Execute JavaScript code in the secure Deno sandbox.
    
    Args:
        code: The JavaScript code string to execute.
        memory_limit_mb: Max RAM (Heap) in Megabytes. Defaults to 64MB.
        max_run_time_ms: Max execution time in milliseconds before SIGKILL.
        allow_internet: Whether the code can use fetch and network resources.
        fs_access_folder: Absolute path to the allowed directory.
        fs_read: Allow read access to the folder.
        fs_write: Allow write access to the folder.
        function_name: Optional name of the function to call.
        args: Optional list of arguments to pass to the function.
        call_stack: A list tracking the parent invocations to prevent cyclic recursion.
        
    Returns:
        A dictionary containing the exit status and stdout/stderr as returned by the sandbox API.
    """
    payload = {
        "code": code,
        "memoryLimitMB": memory_limit_mb,
        "maxRunTimeMs": max_run_time_ms,
        "allowInternet": allow_internet
    }

    if function_name is not None:
        payload["functionName"] = function_name
    if args is not None:
        payload["args"] = args
    if call_stack is not None:
        payload["callStack"] = call_stack
    
    if fs_access_folder is not None:
        payload["fsAccess"] = {
            "folder": fs_access_folder,
            "read": fs_read,
            "write": fs_write
        }
        
    timeout = (max_run_time_ms / 1000.0) + 2.0
        
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            response = await client.post("http://localhost:8000/execute", json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.RequestError as exc:
            return {
                "success": False,
                "exitCode": -1,
                "stdout": "",
                "stderr": f"Error communicating with sandbox: {exc}"
            }
        except httpx.HTTPStatusError as exc:
            return {
                "success": False,
                "exitCode": -1,
                "stdout": "",
                "stderr": f"Sandbox returned HTTP {exc.response.status_code}: {exc.response.text}"
            }
        except ValueError as exc:
            return {
                "success": False,
                "exitCode": -1,
                "stdout": "",
                "stderr": f"Invalid JSON response from sandbox: {exc}"
            }
