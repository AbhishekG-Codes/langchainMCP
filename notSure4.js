import dotenv from "dotenv";
dotenv.config();

import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { MultiServerMCPClient } from "@langchain/mcp-adapters";
import { HumanMessage, ToolMessage } from "@langchain/core/messages";

const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const MDB_MCP_API_CLIENT_ID = process.env.MDB_MCP_API_CLIENT_ID;
const MDB_MCP_API_CLIENT_SECRET = process.env.MDB_MCP_API_CLIENT_SECRET;
const MONGODB_CONNECTION_STRING = process.env.MONGODB_CONNECTION_STRING;

async function main() {
    console.log("LOG: --- Starting MCP Client ---");

    const mcpClient = new MultiServerMCPClient({
        MongoDB: {
            transport: "stdio",
            command: "npx",
            args: ["-y", "mongodb-mcp-server@latest", "--disableAtlasLocal"],
            env: { MDB_MCP_API_CLIENT_ID, MDB_MCP_API_CLIENT_SECRET }
        }
    });

    try {
        const allTools = await mcpClient.getTools();
        
        const neededTools = ["connect", "list-databases"];
        const tools = allTools.filter(t => neededTools.includes(t.name));
        
        if (tools.length !== 2) {
            console.error("⚠️ Warning: Could not find both tools. Found:", tools.map(t => t.name));
        } else {
            console.log(`LOG: Tools prepared: ${tools.map(t => t.name).join(", ")}`);
        }

        const connectTool = tools.find(t => t.name === 'connect');
        if (connectTool) {
            console.log("LOG: Connecting to MongoDB...");
            await connectTool.invoke({ connectionString: MONGODB_CONNECTION_STRING });
            console.log("LOG: Connected successfully.");
        }

        const model = new ChatGoogleGenerativeAI({
            apiKey: GEMINI_API_KEY,
            model: "gemini-2.5-flash", 
            temperature: 0
        }).bindTools(tools);

        const prompt = "List all the databases currently connected to the server. Respond with a JSON array of database names only.";
        console.log(`\n--- User Prompt: "${prompt}" ---`);

        const aiMsg = await model.invoke([new HumanMessage(prompt)]);

        if (aiMsg.tool_calls?.length > 0) {
            const toolCall = aiMsg.tool_calls[0];
            console.log(`LOG: AI requested tool: ${toolCall.name}`);

            const selectedTool = tools.find(t => t.name === toolCall.name);
            const toolOutput = await selectedTool.invoke(toolCall.args);
            
            console.log("LOG: Tool Output Received:", toolOutput);

            const finalResponse = await model.invoke([
                new HumanMessage(prompt),
                aiMsg,
                new ToolMessage({
                    tool_call_id: toolCall.id,
                    content: JSON.stringify(toolOutput),
                    name: toolCall.name
                })
            ]);

            console.log("\n✅ Final Answer (JSON):");
            console.log(finalResponse.content);
        } else {
            console.log("LOG: AI Response (No tools called):", aiMsg.content);
        }

    } catch (e) {
        console.error("\nERROR:", e.message);
    } finally {
        await mcpClient.close();
    }
}

main();