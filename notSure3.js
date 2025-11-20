import dotenv from "dotenv";
dotenv.config();

import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { MultiServerMCPClient } from "@langchain/mcp-adapters";

const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const MDB_MCP_API_CLIENT_ID = process.env.MDB_MCP_API_CLIENT_ID;
const MDB_MCP_API_CLIENT_SECRET = process.env.MDB_MCP_API_CLIENT_SECRET;
const MONGODB_CONNECTION_STRING = process.env.MONGODB_CONNECTION_STRING;

async function callListDatabasesManually(rawTools) {
    console.log("\n--- Manual list-databases Tool Execution ---");

    const listDatabasesTool = rawTools.find(
        (tool) => tool.name === "list-databases"
    );

    if (!listDatabasesTool) {
        console.error("ERROR: 'list-databases' tool not found in the fetched tools.");
        return;
    }
    
    try {
        const result = await listDatabasesTool.func({});

        console.log("✅ Manual Tool Call SUCCESSFUL:");
        console.log("Database List Result:");
        console.log(JSON.stringify(result, null, 2)); 
        
        // --- START FIX: Custom Parsing Logic ---
        const untrustedData = result[0].find(item => item.text.includes('<untrusted-user-data')).text;
        
        // Regex to extract the lines containing "Name: database_name, Size: X bytes"
        const dbNameRegex = /Name: ([^,]+), Size: (\d+) bytes/g;
        
        const dbList = [];
        let match;
        while ((match = dbNameRegex.exec(untrustedData)) !== null) {
            dbList.push({ name: match[1], size: match[2] });
        }
        // --- END FIX ---
        
        console.log("\nParsed Database Names:");
        // Only map the names for clean output
        console.log(dbList.map(db => db.name)); 

    } catch (e) {
        // If the error is still a parsing issue, you'll see it here.
        console.error("❌ Manual Tool Call FAILED. Check your connection setup or parsing logic.");
        console.error("Tool execution error:", e.message);
    }
}

async function main() {
    console.log("LOG: --- Starting MCP Client Connection ---");

    const model = new ChatGoogleGenerativeAI({
        apiKey: GEMINI_API_KEY,
        model: "gemini-2.5-flash",
        temperature: 0
    });
    console.log("LOG: ChatGoogleGenerativeAI model initialized.");

    const mcpClient = new MultiServerMCPClient({
        MongoDB: {
            transport: "stdio",
            command: "npx",
            args: ["-y", "mongodb-mcp-server@latest", "--disableAtlasLocal"],
            env: { MDB_MCP_API_CLIENT_ID, MDB_MCP_API_CLIENT_SECRET }
        }
    });
    console.log("LOG: MultiServerMCPClient initialized.");

    let rawTools;
    try {
        rawTools = await mcpClient.getTools();
        console.log(`\nLOG: Successfully fetched ${rawTools.length} raw tools from MongoDB MCP Server:`);

        const connectTool = rawTools.find(t => t.name === 'connect');
        if (connectTool) {
            await connectTool.func({ connectionString: process.env.MONGODB_CONNECTION_STRING });
        }

        await callListDatabasesManually(rawTools);
    } catch (e) {
        console.error("\nERROR: Could not fetch tools from MCP Client:", e.message);
    }

    // 5. Close MCP client cleanly
    try {
        await mcpClient.close();
        console.log("LOG: MultiServerMCPClient closed.");
    } catch (e) {
        console.log("WARN: failed to close mcpClient:", e?.message || e);
    }

    console.log("LOG: --- Execution finished ---");
}

main().catch(err => {
    console.error("🛑 FATAL ERROR DURING EXECUTION 🛑", err);
    process.exit(1);
});