import dotenv from "dotenv";
dotenv.config();

import { createAgent } from "langchain";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { MultiServerMCPClient } from "@langchain/mcp-adapters"; 

// --- Configuration Checks ---
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const MDB_MCP_API_CLIENT_ID = process.env.MDB_MCP_API_CLIENT_ID;
const MDB_MCP_API_CLIENT_SECRET = process.env.MDB_MCP_API_CLIENT_SECRET;
const MONGODB_CONNECTION_STRING = process.env.MONGODB_CONNECTION_STRING;

// Utility function to check environment
function envOk() {
  return Boolean(GEMINI_API_KEY);
}

// Model Builder
async function makeGeminiModel() {
  if (!GEMINI_API_KEY) throw new Error("GEMINI_API_KEY missing");
  const config = {
    apiKey: GEMINI_API_KEY,
    model: "gemini-2.5-flash",
    temperature: 0
  };
  return new ChatGoogleGenerativeAI(config);
}

// --- Main Execution ---
async function main() {
  console.log("LOG: --- Starting main execution ---");
  
  if (!envOk()) {
    console.error("ERROR: GEMINI_API_KEY not found in .env");
    process.exit(1);
  }

  // 1. Initial Checks
  if (!MONGODB_CONNECTION_STRING) {
    console.error("ERROR: MONGODB_CONNECTION_STRING not found in .env. Cannot proceed with MongoDB.");
    process.exit(1);
  }
  
  console.log("LOG: Gemini and MongoDB environment variables loaded.");

  const model = await makeGeminiModel();

  // 2. Initialize the MCP Client with the CORRECTED STRUCTURE
  const mcpClient = new MultiServerMCPClient({
    MongoDB: {
      transport: "stdio",
      command: "npx",
      args: [
        "-y", 
        "mongodb-mcp-server@latest", 
        "--readOnly" 
      ],
      env: {
        MDB_MCP_API_CLIENT_ID: MDB_MCP_API_CLIENT_ID,
        MDB_MCP_API_CLIENT_SECRET: MDB_MCP_API_CLIENT_SECRET
      }
    } 
  });
  console.log("LOG: MultiServerMCPClient initialized.");

  // 3. Fetch the tools (This is where the server is launched and the error might be)
  console.log("LOG: Attempting to start MCP Server and fetch tools...");
  const tools = await mcpClient.getTools(); 
  console.log(`LOG: Successfully loaded ${tools.length} MongoDB tools.`);

  // 4. Agent Execution
  const agent = createAgent({
    model,
    tools,
    systemPrompt: "You are a concise assistant. Use tools when appropriate.",
    verbose: true,
  });
  console.log("LOG: Agent created. Invoking...");

  const userMessage = "List all databases in the MongoDB cluster.";

  const result = await agent.invoke({
    messages: [{ role: "user", content: userMessage }]
  });

  const last = result.messages?.at(-1)?.content;
  console.log("=== Final assistant text ===");
  console.log(last);
  
  await mcpClient.close();
  console.log("LOG: --- Execution finished successfully ---");
}

main().catch(err => {
  // 🛑 The original catch block might be too simple. Let's make sure it prints the error.
  console.error("🛑 FATAL ERROR DURING EXECUTION 🛑");
  console.error(err.stack || err.message || err);
  process.exit(1);
});