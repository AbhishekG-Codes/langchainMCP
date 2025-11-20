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

    // Initialize mcpClient first to fetch tools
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
        // 1. Fetch Tools
        rawTools = await mcpClient.getTools();
        console.log(`\nLOG: Successfully fetched ${rawTools.length} raw tools from MongoDB MCP Server:`);

        // 2. Connect to MongoDB
        const connectTool = rawTools.find(t => t.name === 'connect');
        if (connectTool) {
            console.log("LOG: Attempting to connect using connection string...");
            await connectTool.func({ connectionString: MONGODB_CONNECTION_STRING });
            console.log("LOG: Connection successful.");
        }

        // 3. Convert tools for the model
        const wrappedTools = rawTools.map(t => {
            return {
                name: t.name,
                description: t.description || t.lc_kwargs?.description || '',
                // agent / langchain expects a callable. We forward the input to the MCP tool func.
                // Keep wrapper small and defensive.
                run: async (input = {}) => {
                    try {
                        // many tools expect an object shaped to their schema; forward as-is.
                        const out = await t.func(input);
                        // Some MCP tools return content_and_artifact arrays; normalize to what you need.
                        return out;
                    } catch (err) {
                        // bubble up an informative error to the agent
                        throw new Error(`Tool (${t.name}) failed: ${err?.message || err}`);
                    }
                }
            };
        });

        console.log("LOG: built", wrappedTools, "wrapped tools for agent.");

        // 4. Initialize the Model WITH the tools in the constructor
        const model = new ChatGoogleGenerativeAI({
            apiKey: GEMINI_API_KEY,
            model: "gemini-2.5-flash",
            temperature: 0,
            tools: wrappedTools
        });
        console.log("LOG: ChatGoogleGenerativeAI model initialized (with tools).");

        // 5. Invoke the AI
        const prompt = "List all the databases currently connected to the server. Respond with a JSON array of database names only, e.g., ['db1', 'db2'].";
        console.log(`\n--- Invoking AI: "${prompt}" ---`);

        const response = await model.invoke(prompt);

        // 6. Process the Clean AI Response
        console.log("AI Tool Call Successful:");

        try {
            const cleanDbList = JSON.parse(response.content);
            console.log("Parsed Database Names (Clean LLM Output):", cleanDbList);
        } catch (parseError) {
            console.error("AI did not return valid JSON. Raw output:", response.content);
        }

    } catch (e) {
        console.error("\nERROR:", e.message);
    }

    // 7. Close MCP client cleanly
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