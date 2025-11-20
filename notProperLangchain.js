import dotenv from "dotenv";
dotenv.config();

import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { MultiServerMCPClient } from "@langchain/mcp-adapters";

const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const MDB_MCP_API_CLIENT_ID = process.env.MDB_MCP_API_CLIENT_ID;
const MDB_MCP_API_CLIENT_SECRET = process.env.MDB_MCP_API_CLIENT_SECRET;
const MONGODB_CONNECTION_STRING = process.env.MONGODB_CONNECTION_STRING;

function extractJSON(text) {
    // 1. Try to detect JSON inside code fences ```json ... ```
    const fence = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
    if (fence) {
        try {
            return JSON.parse(fence[1]);
        } catch (_) { }
    }

    // 2. Try to detect a JSON object anywhere in the text
    const obj = text.match(/\{[\s\S]*\}/);
    if (obj) {
        try {
            return JSON.parse(obj[0]);
        } catch (_) { }
    }

    return null;
}

async function main() {
    console.log("LOG: --- Starting MCP Client Connection ---");

    const mcpClient = new MultiServerMCPClient({
        MongoDB: {
            transport: "stdio",
            command: "npx",
            args: ["-y", "mongodb-mcp-server@latest", "--disableAtlasLocal"],
            env: { MDB_MCP_API_CLIENT_ID, MDB_MCP_API_CLIENT_SECRET },
        },
    });

    try {
        // 1) Fetch all tools
        const rawTools = await mcpClient.getTools();
        console.log("Fetched tools:", rawTools.map(t => t.name));

        // 2) Connect using the connect tool (this part using .invoke() is correct)
        const connectTool = rawTools.find(t => t.name === "connect");
        if (connectTool) {
            await connectTool.invoke({ connectionString: MONGODB_CONNECTION_STRING });
            console.log("Connected via connectTool.invoke()");
        }

        // 3) Prepare a simple description list for Gemini (name + description only)
        const toolSummaries = rawTools.map(t => `- ${t.name}: ${t.description || "no description"}`).join("\n");
        console.log(typeof toolSummaries);
        const userInput = "List all the databases";

        const prompt = `
You are a tool selector.

You are given a list of tools from a MongoDB MCP server.

TOOLS:
${toolSummaries}

USER REQUEST:
"${userInput}"

TASK:
1. Choose exactly ONE tool that best matches the user request.
2. Respond with ONLY the tool name and if any arguments required in json format, nothing else.   
`;

        // 4) Create Gemini model WITHOUT tools[] / bindTools()
        const model = new ChatGoogleGenerativeAI({
            apiKey: GEMINI_API_KEY,
            model: "gemini-2.5-flash",
            temperature: 0,
        });

        const aiResponse = await model.invoke(prompt);

        const jsonData = extractJSON(aiResponse.content);

        console.log("Gemini chose tool:", jsonData);

        // 5) Find that tool and run it via invoke()
        const chosenTool = rawTools.find(t => t.name === jsonData.tool_code);
        if (!chosenTool) {
            throw new Error(`Tool not found for name: ${jsonData.tool_code}`);
        }

        const toolResult = await chosenTool.invoke({});
        console.log("Tool result:", toolResult);
    } catch (err) {
        console.error("ERROR:", err);
    } finally {
        await mcpClient.close();
        console.log("LOG: --- Execution finished ---");
    }
}

main().catch(err => {
    console.error("FATAL:", err);
    process.exit(1);
});
