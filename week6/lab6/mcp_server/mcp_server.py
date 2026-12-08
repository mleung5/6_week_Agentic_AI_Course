import sys
import os
import time

# Add the project root to the Python path so it can find the 'server' and 'shared' packages
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#from mcp.server import MCPServer
from mcp.server.fastmcp import FastMCP
from mcp_server.knowledge import lookup_knowledge
from shared.schemas import KnowledgeArticle
from pydantic import Field

# Initialize the MCPServer
print("\n[Server] Initializing week2-kb-server...", file=sys.stderr)
# In mcp 1.x, host and port are configured on the settings object.
mcp = FastMCP("week2-kb-server", host="0.0.0.0", port=8000)

@mcp.tool()
def lookup_knowledge_tool(
    query: str = Field(..., description="The search query.", min_length=2, max_length=200),
    max_results: int = Field(3, description="Maximum number of articles to return.", ge=1, le=10)
    ) -> list[KnowledgeArticle]:
    """ 
    Search the IT knowledge base for articles relevant to a query. 
 
    Use this tool when a ticket describes an IT issue and you need 
    grounded evidence to recommend a resolution. Do not use it for 
    non-IT requests. 
 
    Args: 
        query: The search query. Should be 2-200 characters. 
        max_results: Maximum number of articles to return (1-10). Default 3. 
 
    Returns: 
        A list of KnowledgeArticle objects with article_id, title, and body. 
    """ 

    # This print happens only if validation PASSES
    print(f"\n[Server] Tool invoked! Query: '{query}', Max: {max_results}", file=sys.stderr)

    # Simulate database lookup latency
    time.sleep(4)  

    results = lookup_knowledge(query, max_results)
    
    print(f"\n[Server] Returning {len(results)} articles.", file=sys.stderr)
    return results

if __name__ == "__main__":
    # we now start the streamable HTTP method for MCP client/server to communicate
    print("\n[Server] Starting HTTP transport. Listening to traffic of server port 8000  ...", file=sys.stderr)
    mcp.run(transport="streamable-http")