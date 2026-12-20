"""
FastAPI server for the 10 CrewAI projects.

Every route is a POST with a text-only JSON body and a JSON reply:

    POST /agent1 ... /agent10
    request : {"input": "......"}
    response: {"output": "....."}

Run:
    export GEMINI_API_KEY="your-key"
    uvicorn app:app --host 0.0.0.0 --port 8000
    (or: python app.py)

Interactive docs: http://localhost:8000/docs
"""

import csv
import io
import logging
import os
import re
import threading
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal, Type

# Keep CrewAI quiet and non-interactive when it runs inside a server.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

try:  # optional: load GEMINI_API_KEY from a .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import pandas as pd
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from crewai import LLM, Agent, Crew, Process, Task
from crewai.flow.async_feedback import HumanFeedbackPending, HumanFeedbackProvider
from crewai.flow.flow import Flow, and_, listen, or_, router, start
from crewai.flow.human_feedback import HumanFeedbackResult, human_feedback
from crewai.flow.persistence import SQLiteFlowPersistence
from crewai.tools import BaseTool, tool
from crewai_tools import FileReadTool, ScrapeWebsiteTool

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("crewai-api")


# =============================================================================
# Shared setup
# =============================================================================

DEFAULT_MODEL = "gemini/gemini-3.1-flash-lite-preview"
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "outputs")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_csv_lock = threading.Lock()  # results.csv / leads.csv are shared, append-only files


class UserInputError(ValueError):
    """The text sent in `input` could not be used (returned as HTTP 400)."""


class AgentRequest(BaseModel):
    input: str = Field(..., min_length=1, description="Text input for the agent.")


class AgentResponse(BaseModel):
    output: str


@lru_cache(maxsize=None)
def get_llm(temperature: float, model: str = DEFAULT_MODEL, max_tokens: int | None = None) -> LLM:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    kwargs = {"model": model, "api_key": api_key, "temperature": temperature}
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    return LLM(**kwargs)


def new_run_dir(prefix: str) -> Path:
    """A fresh folder per request so parallel requests never overwrite each other."""
    path = OUTPUT_DIR / f"{prefix}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def result_text(result) -> str:
    """Plain text of a crew result."""
    return (getattr(result, "raw", None) or str(result)).strip()


URL_RE = re.compile(r"(?:https?://)?(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s,;]*)?", re.I)


def normalize_url(url: str) -> str:
    url = url.strip().rstrip(".,;)")
    return url if url.startswith(("http://", "https://")) else "https://" + url


# ----- tools shared by several projects --------------------------------------

class SearchInput(BaseModel):
    query: str = Field(..., description="A focused web search query.")


class DuckDuckGoSearchTool(BaseTool):
    name: str = "DuckDuckGo Search"
    description: str = (
        "Search the public web with DuckDuckGo. Input a focused query and "
        "return result titles, snippets, and URLs."
    )
    args_schema: Type[BaseModel] = SearchInput

    def _run(self, query: str) -> str:
        try:
            results = DDGS().text(query, max_results=6)
            if not results:
                return "No search results were returned. Try a more specific query."
            return "\n\n".join(
                f"{i}. {r.get('title', 'Untitled')}\n"
                f"   Summary: {r.get('body', 'No summary available')}\n"
                f"   URL: {r.get('href', 'No URL available')}"
                for i, r in enumerate(results, 1)
            )
        except Exception as exc:
            return f"Search failed: {type(exc).__name__}: {exc}"


class FileWriterInput(BaseModel):
    filename: str = Field(..., description="Output filename, e.g. blog_post.md")
    content: str = Field(..., description="Complete content to save.")


class SafeFileWriterTool(BaseTool):
    """Writes only inside this request's own output folder."""

    name: str = "FileWriterTool"
    description: str = (
        "Save text content to a file. Provide a filename (no folders) and the "
        "complete content."
    )
    args_schema: Type[BaseModel] = FileWriterInput
    output_dir: str = "."

    def _run(self, filename: str, content: str) -> str:
        target = Path(self.output_dir) / Path(filename).name
        target.write_text(content, encoding="utf-8")
        return f"Successfully saved {len(content)} characters to {target.name}"


# =============================================================================
# 1. Blog Post Crew  (sequential: researcher -> writer -> editor)
# =============================================================================

def blog_post_crew(text: str) -> str:
    topic = text.strip()
    run_dir = new_run_dir("blog")
    llm = get_llm(0.4, max_tokens=4096)
    search_tool = DuckDuckGoSearchTool()
    file_writer = SafeFileWriterTool(output_dir=str(run_dir))

    researcher = Agent(
        role="Blog Researcher",
        goal=(
            "Research the given blog topic using reliable, relevant web sources. "
            "Collect accurate facts, useful examples, recent developments where relevant, "
            "and source URLs. Separate verified facts from uncertain claims."
        ),
        backstory=(
            "You are a careful research analyst. You prioritize credible sources, "
            "cross-check important claims, and give the writer concise, well-organized notes."
        ),
        tools=[search_tool], llm=llm, verbose=False, allow_delegation=False,
    )
    writer = Agent(
        role="Blog Writer",
        goal=(
            "Turn the research into an engaging, clear blog post of approximately 600 words "
            "for the intended audience."
        ),
        backstory=(
            "You are an experienced blog writer. You explain ideas clearly, use a strong "
            "opening, informative headings, concrete examples, and a useful conclusion. "
            "You do not invent facts or citations."
        ),
        llm=llm, verbose=False, allow_delegation=False,
    )
    editor = Agent(
        role="Blog Editor",
        goal=(
            "Edit the draft for factual consistency, clarity, structure, grammar, tone, "
            "readability, and Markdown formatting, then save the final post."
        ),
        backstory=(
            "You are a meticulous editor. You remove repetition and unsupported claims, "
            "preserve accurate source links, improve transitions, and deliver publication-ready copy."
        ),
        tools=[file_writer], llm=llm, verbose=False, allow_delegation=False,
    )

    research_task = Task(
        description=(
            "Research this topic: {topic}\n\n"
            "Use web search to gather useful information from multiple relevant sources. "
            "Provide: (1) a short topic overview, (2) key facts and explanations, "
            "(3) practical examples or applications, (4) important caveats or differing views, "
            "and (5) source titles and URLs. Do not fabricate sources or statistics."
        ),
        expected_output=(
            "A structured research brief with key findings, evidence, examples, caveats, "
            "and source URLs that the writer can use."
        ),
        agent=researcher,
    )
    writing_task = Task(
        description=(
            "Write an approximately 600-word blog post about {topic}, using the research brief. "
            "Target audience: curious general readers. Use an engaging title, a compelling "
            "introduction, descriptive Markdown headings, clear explanations, relevant examples, "
            "and a concise conclusion. Include source links naturally in a short 'Sources' section. "
            "Do not add unsupported claims. Return only the blog post in Markdown."
        ),
        expected_output="A complete approximately 600-word Markdown blog post with source links.",
        agent=writer, context=[research_task],
    )
    editing_task = Task(
        description=(
            "Review and improve the draft for factual accuracy against the research brief, "
            "grammar, clarity, flow, tone, repetition, and Markdown formatting. Keep it near "
            "600 words. Preserve useful source links and remove any unsupported claims. "
            "Save the final Markdown content to a file named `blog_post.md` using the "
            "FileWriterTool. Ensure the saved file contains the complete final post. "
            "Return the final edited post."
        ),
        expected_output="A polished final Markdown blog post, saved as blog_post.md.",
        agent=editor, context=[research_task, writing_task],
    )

    crew = Crew(
        agents=[researcher, writer, editor],
        tasks=[research_task, writing_task, editing_task],
        process=Process.sequential, verbose=False,
    )
    result = crew.kickoff(inputs={"topic": topic})

    saved = run_dir / "blog_post.md"
    if saved.exists() and saved.read_text(encoding="utf-8").strip():
        return saved.read_text(encoding="utf-8").strip()
    return result_text(result)


# =============================================================================
# 2. Competitor Analysis Crew  (hierarchical: manager delegates to 4 agents)
#    input: the industry/product category plus up to 3 competitor URLs
#    e.g.  "project management software: asana.com, trello.com, monday.com"
# =============================================================================

def competitor_analysis_crew(text: str) -> str:
    urls = [normalize_url(m.group(0)) for m in URL_RE.finditer(text)]
    urls = list(dict.fromkeys(urls))  # de-duplicate, keep order
    if not 1 <= len(urls) <= 3:
        raise UserInputError(
            "Send the industry plus 1-3 competitor website URLs, e.g. "
            "'project management software: asana.com, trello.com, monday.com'."
        )
    industry = URL_RE.sub(" ", text)
    industry = re.sub(r"\b(industry|product category|competitors?)\s*:", " ", industry, flags=re.I)
    industry = re.sub(r"[\s,;:|\-]+", " ", industry).strip() or "General"
    competitors = "\n".join(f"- {u}" for u in urls)

    llm = get_llm(0.3)
    scrape_tools = [ScrapeWebsiteTool(website_url=u) for u in urls]
    news_tool = DuckDuckGoSearchTool()

    site_scraper = Agent(
        role="Competitor Website Researcher",
        goal="Extract accurate and detailed information about competitors from their official websites.",
        backstory=(
            "You are an expert web researcher specializing in competitive intelligence. "
            "You examine company websites to identify their products, services, features, "
            "target audiences, value propositions and positioning."
        ),
        tools=scrape_tools, llm=llm, verbose=False, allow_delegation=False,
    )
    pricing_analyst = Agent(
        role="Competitor Pricing Analyst",
        goal="Analyze competitor pricing models, subscription plans, pricing strategies and feature availability.",
        backstory=(
            "You are a SaaS pricing intelligence analyst. You specialize in understanding "
            "pricing structures, subscription models, free trials, premium features and "
            "competitive pricing advantages."
        ),
        tools=scrape_tools, llm=llm, verbose=False, allow_delegation=False,
    )
    news_analyst = Agent(
        role="Competitor News Analyst",
        goal="Identify relevant news, announcements, product launches and recent developments involving competitors.",
        backstory=(
            "You are a market intelligence researcher who tracks competitor activities and "
            "industry developments. You use search results to identify important changes in "
            "the competitive landscape."
        ),
        tools=[news_tool], llm=llm, verbose=False, allow_delegation=False,
    )
    strategist = Agent(
        role="Competitive Strategy Consultant",
        goal="Transform competitor research into actionable competitive intelligence and a comprehensive SWOT analysis.",
        backstory=(
            "You are a senior business strategist with expertise in market research, "
            "competitive positioning, SWOT analysis and business strategy. You synthesize "
            "research from multiple specialists and identify meaningful strategic insights."
        ),
        llm=llm, verbose=False, allow_delegation=False,
    )

    website_task = Task(
        description="""
    Analyze the following competitor websites in the {industry} industry:

    {competitors}

    For EACH competitor, investigate:
    1. Company overview
    2. Products and services
    3. Main product features
    4. Target audience
    5. Unique selling proposition
    6. Technology or capabilities mentioned
    7. Market positioning

    Use the website scraping tools to examine the official websites.
    Keep the findings separate for each competitor.
    Do not invent information. Clearly mention when information cannot be found.
    """,
        expected_output=(
            "A structured competitor-wise website research report containing company "
            "descriptions, products, features, target customers and competitive positioning."
        ),
        agent=site_scraper,
    )
    pricing_task = Task(
        description="""
    Analyze the pricing strategies of the following competitors in the {industry} industry:

    {competitors}

    Investigate:
    1. Available pricing plans
    2. Monthly and annual pricing
    3. Free plans and free trials
    4. Features included in each plan
    5. Premium features
    6. Pricing differences
    7. Relative affordability
    8. Competitive pricing advantages

    Use the website scraping tools to inspect official pricing pages.
    Present the findings in a comparison table.

    IMPORTANT: Never invent prices. If pricing information is unavailable, explicitly
    mention it. Distinguish between confirmed prices and estimates.
    """,
        expected_output=(
            "A competitor-wise pricing analysis with a comparison table, available plans, "
            "prices, features and pricing advantages."
        ),
        agent=pricing_analyst,
    )
    news_task = Task(
        description="""
    Research recent developments involving these competitors:

    {competitors}

    Industry: {industry}

    Search for:
    1. Recent product launches
    2. New features and updates
    3. Funding announcements
    4. Partnerships and acquisitions
    5. Company expansions
    6. Important industry developments
    7. Competitor-related market trends

    Use DuckDuckGo search. Prioritize recent and relevant information.
    Include the publication date when available. Include source URLs for all important findings.
    Do not present unverified search snippets as confirmed facts.
    If a development cannot be verified, label it accordingly.
    """,
        expected_output=(
            "A structured news intelligence report containing competitor-wise developments, "
            "dates, summaries and source URLs."
        ),
        agent=news_analyst,
    )
    strategy_task = Task(
        description="""
    You are given three research reports:
    1. Website research
    2. Pricing analysis
    3. News analysis

    Industry: {industry}

    Competitors:
    {competitors}

    Analyze all the research and prepare a comprehensive competitor analysis report.

    Your report MUST contain the following sections:

    # 1. Executive Summary
    # 2. Competitor Overview
    # 3. Product and Feature Comparison (comparison table)
    # 4. Pricing Comparison
    # 5. Recent Developments
    # 6. SWOT Analysis (Strengths, Weaknesses, Opportunities, Threats for EACH competitor;
    #    use evidence, and distinguish observed facts from strategic inferences)
    # 7. Competitive Benchmarking (capabilities, pricing, innovation, positioning, customer targeting)
    # 8. Market Opportunities (gaps in existing offerings)
    # 9. Strategic Recommendations (how a new entrant could differentiate)
    # 10. Sources and Limitations (source URLs, missing or unavailable information)

    IMPORTANT:
    - Do not invent facts or prices.
    - Avoid unsupported conclusions.
    - Use Markdown tables wherever appropriate.
    - Make the report detailed, professional and actionable.
    - Ensure every competitor is covered.
    """,
        expected_output=(
            "A comprehensive, professionally structured Markdown competitor analysis report "
            "containing all ten sections, comparison tables, individual SWOT analyses, "
            "strategic recommendations and source references."
        ),
        agent=strategist, context=[website_task, pricing_task, news_task],
    )

    crew = Crew(
        agents=[site_scraper, pricing_analyst, news_analyst, strategist],
        tasks=[website_task, pricing_task, news_task, strategy_task],
        process=Process.hierarchical, manager_llm=llm, verbose=False,
    )
    result = crew.kickoff(inputs={"industry": industry, "competitors": competitors})
    report = result_text(result)
    (new_run_dir("competitor") / "report.md").write_text(report, encoding="utf-8")
    return report


# =============================================================================
# 3. Meeting Notes Crew  (3 async tasks -> formatter)
#    input: the meeting transcript text
# =============================================================================

def meeting_notes_crew(text: str) -> str:
    run_dir = new_run_dir("meeting")
    transcript_path = run_dir / "transcript.txt"
    transcript_path.write_text(text, encoding="utf-8")

    llm = get_llm(0.3)
    file_reader = FileReadTool(file_path=str(transcript_path))

    summarizer = Agent(
        role="Meeting Summarizer",
        goal="Create a concise 5-line summary of the meeting.",
        backstory="You are an expert meeting analyst who identifies the most important discussion points.",
        tools=[file_reader], llm=llm, verbose=False,
    )
    action_finder = Agent(
        role="Action Item Finder",
        goal="Identify all action items, responsible owners and deadlines.",
        backstory="You carefully analyze meeting discussions to identify tasks and responsibilities.",
        tools=[file_reader], llm=llm, verbose=False,
    )
    decision_logger = Agent(
        role="Decision Logger",
        goal="Extract all important decisions made during the meeting.",
        backstory="You are an expert at identifying finalized decisions and agreements.",
        tools=[file_reader], llm=llm, verbose=False,
    )
    formatter = Agent(
        role="Meeting Notes Formatter",
        goal="Combine all meeting outputs into a well-structured Markdown document.",
        backstory="You create professional meeting notes that are clear, organized and easy to follow.",
        llm=llm, verbose=False,
    )

    summary_task = Task(
        description=(
            "Analyze this meeting transcript:\n\n{transcript}\n\n"
            "Create an accurate summary in exactly 5 bullet points."
        ),
        expected_output="A concise 5-point meeting summary.",
        agent=summarizer, async_execution=True,
    )
    action_task = Task(
        description=(
            "Analyze this meeting transcript:\n\n{transcript}\n\n"
            "Extract all action items. For each action item identify:\n"
            "- Task description\n- Responsible person\n- Due date\n\n"
            "Do not invent missing owners or deadlines. "
            "Mark unavailable details as Not Specified."
        ),
        expected_output="A structured list of action items with owners and deadlines.",
        agent=action_finder, async_execution=True,
    )
    decision_task = Task(
        description=(
            "Analyze this meeting transcript:\n\n{transcript}\n\n"
            "Identify all decisions finalized during the meeting. "
            "Include important agreements and conclusions. "
            "Do not confuse suggestions with confirmed decisions."
        ),
        expected_output="A list of finalized meeting decisions.",
        agent=decision_logger, async_execution=True,
    )
    format_task = Task(
        description=(
            "Combine the outputs of all three previous tasks.\n\n"
            "Create professional meeting notes with these sections:\n"
            "1. Meeting Summary\n"
            "2. Action Items (use a table with Task, Owner and Due Date)\n"
            "3. Decisions Made\n\n"
            "Keep the document clear, concise and properly formatted. "
            "Do not add information that is not present in the source outputs."
        ),
        expected_output="A complete, well-formatted meeting notes Markdown document.",
        agent=formatter, context=[summary_task, action_task, decision_task],
    )

    crew = Crew(
        agents=[summarizer, action_finder, decision_logger, formatter],
        tasks=[summary_task, action_task, decision_task, format_task],
        process=Process.sequential, verbose=False,
    )
    result = crew.kickoff(inputs={"transcript": text})
    notes = result_text(result)
    (run_dir / "notes.md").write_text(notes, encoding="utf-8")
    return notes


# =============================================================================
# 4. Data Report Crew  (structured output with output_pydantic)
#    input: the weekly sales CSV as text (columns: date, product, quantity,
#    unit_price, and optionally region)
# =============================================================================

class SalesAnalysisInput(BaseModel):
    csv_path: str = Field(description="Path of the sales CSV file")


class PandasSalesAnalysisTool(BaseTool):
    name: str = "Pandas Sales Analysis Tool"
    description: str = (
        "Uses pandas to calculate sales KPIs, product performance, regional revenue, "
        "daily trends and data quality statistics from a CSV file."
    )
    args_schema: Type[BaseModel] = SalesAnalysisInput

    def _run(self, csv_path: str) -> str:
        import json

        df = pd.read_csv(csv_path)
        required = {"date", "product", "quantity", "unit_price"}
        if not required.issubset(df.columns):
            return json.dumps({"error": f"Missing columns: {list(required - set(df.columns))}"})

        missing_in_original = df.isnull().sum().to_dict()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
        df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
        df = df.dropna(subset=["date", "product", "quantity", "unit_price"])
        df["revenue"] = df["quantity"] * df["unit_price"]
        if df.empty:
            return json.dumps({"error": "No valid sales records found."})

        result = {
            "total_revenue": round(float(df["revenue"].sum()), 2),
            "total_units_sold": int(df["quantity"].sum()),
            "total_sales_records": int(len(df)),
            "average_revenue_per_record": round(float(df["revenue"].mean()), 2),
            "best_selling_products": (
                df.groupby("product")["quantity"].sum().sort_values(ascending=False).head(5).to_dict()
            ),
            "revenue_by_product": (
                df.groupby("product")["revenue"].sum().sort_values(ascending=False).to_dict()
            ),
            "daily_revenue": df.groupby(df["date"].dt.strftime("%Y-%m-%d"))["revenue"].sum().to_dict(),
            "missing_values_in_original_data": missing_in_original,
        }
        if "region" in df.columns:
            result["revenue_by_region"] = df.groupby("region")["revenue"].sum().to_dict()
        return json.dumps(result, indent=2, default=str)


class SalesReport(BaseModel):
    title: str = Field(description="Title of the weekly sales report")
    reporting_period: str = Field(description="Period covered by the dataset")
    executive_summary: str = Field(description="Brief overview of sales performance")
    key_metrics: list[str] = Field(description="Important numerical sales metrics")
    insights: list[str] = Field(description="Important business insights")
    recommendations: list[str] = Field(description="Actionable business recommendations")
    data_quality_notes: list[str] = Field(description="Data limitations and quality observations")
    markdown_report: str = Field(description="Complete final report formatted in Markdown")


def data_report_crew(text: str) -> str:
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        raise UserInputError(f"Could not read the input as CSV text: {exc}")
    missing = {"date", "product", "quantity", "unit_price"} - set(df.columns)
    if missing:
        raise UserInputError(
            f"CSV is missing required columns: {sorted(missing)}. "
            "Expected: date, product, quantity, unit_price (and optionally region)."
        )

    run_dir = new_run_dir("report")
    csv_path = run_dir / "sales.csv"
    csv_path.write_text(text, encoding="utf-8")

    llm = get_llm(0.3)
    file_reader = FileReadTool(file_path=str(csv_path))
    pandas_tool = PandasSalesAnalysisTool()

    data_analyst = Agent(
        role="Sales Data Analyst",
        goal="Analyze weekly sales data accurately and identify important sales KPIs, patterns and anomalies.",
        backstory=(
            "You are an experienced data analyst specializing in business intelligence and "
            "sales analytics. You use pandas for accurate calculations and never invent "
            "numerical results."
        ),
        tools=[file_reader, pandas_tool], llm=llm, verbose=False,
    )
    insight_writer = Agent(
        role="Business Insight Writer",
        goal="Convert sales analysis into meaningful business insights and actionable recommendations.",
        backstory=(
            "You are a business intelligence writer who transforms complex analytical results "
            "into clear reports that business managers can understand."
        ),
        llm=llm, verbose=False,
    )
    reviewer = Agent(
        role="Sales Report Reviewer",
        goal="Verify the report's numerical accuracy, consistency, clarity and completeness before publication.",
        backstory=(
            "You are a meticulous reporting auditor. You check every claim against the supplied "
            "analysis, remove unsupported conclusions and ensure the final report is "
            "professional and reliable."
        ),
        llm=llm, verbose=False,
    )

    analysis_task = Task(
        description=(
            "Analyze the weekly sales CSV file at {csv_path}. "
            "Use FileReadTool to inspect the CSV and Pandas Sales Analysis Tool to calculate "
            "the numerical metrics. Identify top-performing products, regional performance, "
            "daily trends and unusual patterns. Return factual findings and numerical "
            "evidence. Do not invent missing information."
        ),
        expected_output=(
            "A detailed sales analysis containing KPIs, product performance, regional "
            "performance, daily trends and data quality observations."
        ),
        agent=data_analyst,
    )
    writing_task = Task(
        description=(
            "Use the sales analysis provided by the Data Analyst. Interpret the results and "
            "identify important business insights. Explain what the numbers indicate, highlight "
            "sales strengths and weaknesses, and provide practical recommendations. "
            "Do not introduce unsupported statistics."
        ),
        expected_output=(
            "A business-oriented interpretation of the sales data with an executive summary, "
            "key insights and actionable recommendations."
        ),
        agent=insight_writer, context=[analysis_task],
    )
    review_task = Task(
        description=(
            "Review the original sales analysis and the insight writer's output. Verify "
            "numerical consistency, remove unsupported claims and correct misleading "
            "interpretations. Produce a complete professional weekly sales report in Markdown "
            "format. Populate every field of the SalesReport structured output."
        ),
        expected_output=(
            "A reviewed weekly sales report with an executive summary, key metrics, insights, "
            "recommendations, data quality notes and a complete Markdown report."
        ),
        agent=reviewer, context=[analysis_task, writing_task], output_pydantic=SalesReport,
    )

    crew = Crew(
        agents=[data_analyst, insight_writer, reviewer],
        tasks=[analysis_task, writing_task, review_task],
        process=Process.sequential, verbose=False,
    )
    result = crew.kickoff(inputs={"csv_path": str(csv_path)})

    report = result.pydantic.markdown_report if result.pydantic else result_text(result)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    return report


# =============================================================================
# 5. Customer Support Flow  (categorize -> router -> handler -> resolve)
#    input: the customer's ticket text
# =============================================================================

class TicketState(BaseModel):
    ticket: str = ""
    category: str = ""
    handler_note: str = ""
    resolution: str = ""


class CustomerSupportFlow(Flow[TicketState]):

    @start()
    def receive_ticket(self):
        return self.state.ticket

    @listen(receive_ticket)
    def categorize_ticket(self, ticket):
        prompt = f"""
        Classify this customer support ticket into exactly one of these categories:

        billing
        account_access
        other

        Ticket: {ticket}

        Return only the category name.
        """
        category = str(get_llm(0.3).call(prompt)).strip().lower()
        if category not in ["billing", "account_access", "other"]:
            category = "other"
        self.state.category = category
        return category

    @router(categorize_ticket)
    def route_by_category(self, category) -> Literal["billing", "account_access", "other"]:
        return category

    @listen("billing")
    def handle_billing(self):
        self.state.handler_note = (
            "Billing issue identified. Forwarded to the billing team with high priority."
        )
        return self.state.handler_note

    @listen("account_access")
    def handle_access(self):
        self.state.handler_note = (
            "Account access issue identified. Forwarded to the account support team with high priority."
        )
        return self.state.handler_note

    @listen("other")
    def handle_other(self):
        self.state.handler_note = (
            "Technical or general issue identified. Forwarded to the general support team."
        )
        return self.state.handler_note

    @listen(or_(handle_billing, handle_access, handle_other))
    def resolve_ticket(self, handler_result):
        prompt = f"""
        You are a customer support representative.

        Customer ticket: {self.state.ticket}
        Category: {self.state.category}
        Handler information: {handler_result}

        Write a short, professional response to the customer.
        Do not claim that the issue is fixed if it has only been forwarded to another team.
        """
        self.state.resolution = str(get_llm(0.3).call(prompt))
        return self.state.resolution


def customer_support_flow(text: str) -> str:
    flow = CustomerSupportFlow()
    flow.kickoff(inputs={"ticket": text})
    return flow.state.resolution.strip()


# =============================================================================
# 6. Resume Screening Flow  (score -> router -> summary | rejection -> save)
#    input: the resume text. Optionally include your own job description:
#        "JOB DESCRIPTION: ... RESUME: ..."
# =============================================================================

DEFAULT_JOB_DESCRIPTION = """
We are hiring a Software Engineering Intern.

Required skills:
- Python or C++
- Data Structures and Algorithms
- OOP
- DBMS
- Problem solving
- Basic knowledge of Machine Learning

Evaluate candidates based on technical skills,
projects, experience and relevance to this job.
"""


def split_resume_input(text: str) -> tuple[str, str]:
    jd = re.search(r"job\s+description\s*:", text, re.I)
    rs = re.search(r"\bresume\s*:", text, re.I)
    if jd and rs:
        if jd.start() < rs.start():
            return text[rs.end():].strip(), text[jd.end():rs.start()].strip()
        return text[rs.end():jd.start()].strip(), text[jd.end():].strip()
    return text.strip(), DEFAULT_JOB_DESCRIPTION.strip()


class ResumeState(BaseModel):
    resume_text: str = ""
    job_description: str = ""
    score: float = 0.0
    summary: str = ""
    rejection_email: str = ""
    status: str = ""


class ResumeScreeningFlow(Flow[ResumeState]):

    @start()
    def load_resume(self):
        return self.state.resume_text

    @listen(load_resume)
    def score_resume(self, resume_text):
        prompt = f"""
        You are an expert technical recruiter.

        JOB DESCRIPTION:
        {self.state.job_description}

        RESUME:
        {resume_text}

        Evaluate the candidate based on:
        - Technical skills
        - Projects
        - Experience
        - Job relevance

        Give a score between 0 and 10.

        Return ONLY the numerical score.
        """
        response = get_llm(0.2).call(prompt)
        match = re.search(r"\d+(?:\.\d+)?", str(response))
        if not match:
            raise ValueError("Invalid score returned by LLM")
        self.state.score = min(10, max(0, float(match.group())))
        return self.state.score

    @router(score_resume)
    def check_score(self):
        return "shortlist" if self.state.score >= 7 else "reject"

    @listen("shortlist")
    def summarize_candidate(self):
        prompt = f"""
        Analyze this shortlisted candidate.

        JOB DESCRIPTION:
        {self.state.job_description}

        RESUME:
        {self.state.resume_text}

        Provide:
        1. Key strengths
        2. Relevant technical skills
        3. Important projects
        4. Skill gaps
        5. Overall recommendation

        Keep it concise.
        """
        self.state.summary = str(get_llm(0.2).call(prompt))
        return "Summary generated"

    @listen("reject")
    def draft_rejection(self):
        prompt = f"""
        Draft a polite and professional rejection email.

        Resume:
        {self.state.resume_text}

        Job Description:
        {self.state.job_description}

        Score:
        {self.state.score}/10

        Do not mention the score.
        Do not invent candidate details.
        Keep it short and respectful.
        """
        self.state.rejection_email = str(get_llm(0.2).call(prompt))
        return "Rejection email generated"

    @listen(or_(summarize_candidate, draft_rejection))
    def save_results(self):
        self.state.status = "Shortlisted" if self.state.score >= 7 else "Rejected"
        row = {
            "Resume": f"resume-{uuid.uuid4().hex[:8]}",
            "Score": self.state.score,
            "Status": self.state.status,
            "Summary": self.state.summary,
            "Rejection Email": self.state.rejection_email,
        }
        path = OUTPUT_DIR / "results.csv"
        with _csv_lock:
            exists = path.exists()
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                if not exists:
                    writer.writeheader()
                writer.writerow(row)
        return row


def resume_screening_flow(text: str) -> str:
    resume_text, job_description = split_resume_input(text)
    if len(resume_text) < 30:
        raise UserInputError(
            "Send the resume text (optionally as 'JOB DESCRIPTION: ... RESUME: ...')."
        )
    flow = ResumeScreeningFlow()
    flow.kickoff(inputs={"resume_text": resume_text, "job_description": job_description})
    s = flow.state
    detail = s.summary if s.status == "Shortlisted" else s.rejection_email
    label = "Candidate summary" if s.status == "Shortlisted" else "Rejection email"
    return f"Status: {s.status}\nScore: {s.score}/10\n\n{label}:\n{detail.strip()}"


# =============================================================================
# 7. Bug Triage Flow  (classify -> router -> bug | feature | answer crew)
#    input: the issue. First line = title, the rest = description.
# =============================================================================

def bug_crew(issue: str):
    llm = get_llm(0.3)
    agent = Agent(
        role="Bug Analyst",
        goal="Analyze bugs and identify their severity",
        backstory="You are an experienced software debugging expert.",
        llm=llm, verbose=False,
    )
    task = Task(
        description=(
            "Analyze this reported bug:\n\n{issue}\n\n"
            "Provide:\n1. Severity: Critical, High, Medium or Low\n2. Reason for severity\n"
            "3. Possible cause\n4. Recommended debugging steps"
        ),
        expected_output="A bug analysis with severity and debugging steps.",
        agent=agent,
    )
    return Crew(agents=[agent], tasks=[task], verbose=False).kickoff(inputs={"issue": issue})


def feature_crew(issue: str):
    llm = get_llm(0.3)
    agent = Agent(
        role="Product Analyst",
        goal="Convert feature requests into clear user stories",
        backstory="You are an expert product analyst.",
        llm=llm, verbose=False,
    )
    task = Task(
        description=(
            "Analyze this feature request:\n\n{issue}\n\n"
            "Create:\n1. Feature summary\n2. User story\n3. Acceptance criteria"
        ),
        expected_output="A well-structured user story with acceptance criteria.",
        agent=agent,
    )
    return Crew(agents=[agent], tasks=[task], verbose=False).kickoff(inputs={"issue": issue})


def answer_crew(issue: str):
    llm = get_llm(0.3)
    agent = Agent(
        role="Documentation Assistant",
        goal="Answer questions using official documentation",
        backstory="You are a technical documentation expert.",
        tools=[ScrapeWebsiteTool(website_url="https://docs.crewai.com/")],
        llm=llm, verbose=False,
    )
    task = Task(
        description=(
            "Answer this question:\n\n{issue}\n\n"
            "Use the official CrewAI documentation. "
            "Give a clear and concise answer. Do not invent information."
        ),
        expected_output="A documentation-based answer.",
        agent=agent,
    )
    return Crew(agents=[agent], tasks=[task], verbose=False).kickoff(inputs={"issue": issue})


class BugTriageState(BaseModel):
    title: str = ""
    body: str = ""
    issue_type: str = ""
    result: str = ""
    final_reply: str = ""


class BugTriageFlow(Flow[BugTriageState]):

    @start()
    def read_issue(self):
        return f"Title: {self.state.title}\nDescription: {self.state.body}"

    @listen(read_issue)
    def classify_issue(self, issue):
        response = get_llm(0.3).call(
            messages=[{
                "role": "user",
                "content": (
                    "Classify this issue into exactly one category: bug, feature, or question.\n\n"
                    f"Issue:\n{issue}\n\nReturn ONLY the category name."
                ),
            }]
        )
        words = str(response).replace("`", " ").split()
        category = words[0].strip(".,:;").lower() if words else "question"
        if category not in ["bug", "feature", "question"]:
            category = "question"
        self.state.issue_type = category
        return category

    @router(classify_issue)
    def route_type(self, category):
        return category

    @listen("bug")
    def run_bug_crew(self):
        self.state.result = result_text(bug_crew(f"{self.state.title}\n{self.state.body}"))
        return self.state.result

    @listen("feature")
    def run_feature_crew(self):
        self.state.result = result_text(feature_crew(f"{self.state.title}\n{self.state.body}"))
        return self.state.result

    @listen("question")
    def run_answer_crew(self):
        self.state.result = result_text(answer_crew(f"{self.state.title}\n{self.state.body}"))
        return self.state.result

    @listen(or_(run_bug_crew, run_feature_crew, run_answer_crew))
    def post_reply(self, result):
        self.state.final_reply = f"Label: {self.state.issue_type}\n\nComment:\n{result}"
        return self.state.final_reply


def bug_triage_flow(text: str) -> str:
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    title = lines[0].strip()
    body = "\n".join(lines[1:]).strip() or title
    flow = BugTriageFlow()
    flow.kickoff(inputs={"title": title, "body": body})
    return flow.state.final_reply.strip()


# =============================================================================
# 8. Content Repurposing Flow  (extract -> 3 crews in parallel -> and_ -> save)
#    input: an article URL, or the article text itself
# =============================================================================

class ContentState(BaseModel):
    article_input: str = ""
    article: str = ""
    key_points: str = ""
    linkedin: str = ""
    twitter: str = ""
    newsletter: str = ""
    output_dir: str = ""


class ContentFlow(Flow[ContentState]):

    @start()
    def load_article(self):
        article_input = self.state.article_input.strip()
        if article_input.startswith("http"):
            article = ScrapeWebsiteTool(website_url=article_input).run()
        else:
            article = article_input
        self.state.article = str(article)
        return self.state.article

    @listen(load_article)
    def extract_points(self, article):
        response = get_llm(0.7, model="gemini/gemini-3.1-flash-lite").call(
            messages=[{
                "role": "user",
                "content": (
                    "Analyze the following article.\n\n"
                    "Extract:\n1. Main topic\n2. Important facts\n3. Key takeaways\n"
                    "4. Important statistics\n5. Target audience\n\n"
                    f"Keep the output concise.\n\nARTICLE:\n{article[:12000]}"
                ),
            }]
        )
        self.state.key_points = str(response)
        return self.state.key_points

    @listen(extract_points)
    def linkedin_crew(self, points):
        self.state.linkedin = self._run_crew(
            "LinkedIn Content Creator",
            "Create engaging professional LinkedIn posts",
            "You are an expert in professional social media writing.",
            "Create a LinkedIn post of approximately 150 words using these key points:\n\n"
            "{points}\n\nInclude:\n- An attention-grabbing hook\n- Main insights\n"
            "- Professional tone\n- Relevant hashtags",
            "A polished LinkedIn post.", points,
        )
        return self.state.linkedin

    @listen(extract_points)
    def twitter_crew(self, points):
        self.state.twitter = self._run_crew(
            "Twitter Content Creator",
            "Convert articles into engaging tweet threads",
            "You specialize in concise and engaging social media content.",
            "Create a Twitter/X thread containing exactly 6 tweets using these key points:\n\n"
            "{points}\n\nRequirements:\n- Each tweet should be concise.\n"
            "- Start with an interesting hook.\n- Maintain a logical flow.\n"
            "- End with a conclusion.\n- Number tweets from 1/6 to 6/6.",
            "A thread containing exactly 6 tweets.", points,
        )
        return self.state.twitter

    @listen(extract_points)
    def newsletter_crew(self, points):
        self.state.newsletter = self._run_crew(
            "Newsletter Writer",
            "Create informative and readable newsletters",
            "You are an experienced newsletter editor.",
            "Create a newsletter using these key points:\n\n{points}\n\nInclude:\n"
            "- An interesting introduction\n- Exactly 3 important bullet points\n"
            "- A short concluding paragraph",
            "A complete newsletter.", points,
        )
        return self.state.newsletter

    @staticmethod
    def _run_crew(role, goal, backstory, description, expected_output, points) -> str:
        llm = get_llm(0.7, model="gemini/gemini-3.1-flash-lite")
        agent = Agent(role=role, goal=goal, backstory=backstory, llm=llm, verbose=False)
        task = Task(description=description, expected_output=expected_output, agent=agent)
        result = Crew(agents=[agent], tasks=[task], verbose=False).kickoff(inputs={"points": points})
        return result_text(result)

    @listen(and_(linkedin_crew, twitter_crew, newsletter_crew))
    def publish_pack(self):
        out = Path(self.state.output_dir)
        (out / "linkedin_post.md").write_text(self.state.linkedin, encoding="utf-8")
        (out / "twitter_thread.md").write_text(self.state.twitter, encoding="utf-8")
        (out / "newsletter.md").write_text(self.state.newsletter, encoding="utf-8")
        return "All 3 content files saved successfully!"


def content_repurposing_flow(text: str) -> str:
    run_dir = new_run_dir("content")
    flow = ContentFlow()
    flow.kickoff(inputs={"article_input": text, "output_dir": str(run_dir)})
    s = flow.state
    return (
        f"## LinkedIn Post\n\n{s.linkedin}\n\n"
        f"## Twitter Thread\n\n{s.twitter}\n\n"
        f"## Newsletter\n\n{s.newsletter}"
    )


# =============================================================================
# 9. Lead Qualification Flow  (enrich crew -> hot/warm/cold router -> log)
#    input: company name and website, e.g. "Acme Corp, https://acme.com"
# =============================================================================

@tool("Scrape Website")
def scrape_website(url: str) -> str:
    """Scrape text content from a publicly accessible website."""
    try:
        url = normalize_url(url)
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for t in soup(["script", "style", "nav", "footer"]):
            t.decompose()
        return soup.get_text(separator=" ", strip=True)[:5000]
    except Exception as e:
        return f"Website scraping failed: {str(e)}"


class LeadState(BaseModel):
    name: str = ""
    website: str = ""
    profile: str = ""
    category: str = ""
    action: str = ""
    output_dir: str = ""


class LeadQualificationFlow(Flow[LeadState]):

    @start()
    def capture_lead(self):
        return self.state.name

    @listen(capture_lead)
    def enrich_lead(self):
        llm = get_llm(0.7)
        agent = Agent(
            role="Lead Research Analyst",
            goal="Research and enrich potential sales leads",
            backstory=(
                "You analyze company websites to identify business activities, products and "
                "potential customer needs."
            ),
            tools=[scrape_website], llm=llm, verbose=False,
        )
        task = Task(
            description="""
    Research this lead:

    Name: {name}
    Website: {website}

    Use the Scrape Website tool.

    Extract:
    1. Company overview
    2. Products or services
    3. Target customers
    4. Potential business requirements
    5. Possible reasons to purchase our services

    If information is unavailable, mention that clearly.
    """,
            expected_output="A concise structured business profile of the lead.",
            agent=agent,
        )
        result = Crew(agents=[agent], tasks=[task], verbose=False).kickoff(
            inputs={"name": self.state.name, "website": self.state.website}
        )
        self.state.profile = result_text(result)
        return self.state.profile

    @router(enrich_lead)
    def score_lead(self):
        result = get_llm(0.7).call(
            messages=[{
                "role": "user",
                "content": f"""
                You are an experienced B2B sales qualification specialist.

                Evaluate the following lead:

                Company: {self.state.name}
                Website: {self.state.website}
                Business Profile: {self.state.profile}

                Evaluate these factors:
                1. Business relevance
                2. Potential demand for our services
                3. Company scale and growth potential
                4. Likelihood of conversion

                Classification:

                HOT: Strong business relevance, significant potential demand and high
                conversion potential.

                WARM: Relevant business with potential demand, but insufficient evidence
                of immediate interest.

                COLD: Low business relevance or very limited potential demand.

                Important:
                - Do not classify a lead as hot merely because it is a famous or large company.
                - Do not classify a relevant business as cold simply because buying intent is unknown.
                - Use the available evidence.

                Return ONLY one word: hot, warm or cold.
                """,
            }]
        )
        category = str(result).strip().lower()
        if "hot" in category:
            self.state.category = "hot"
        elif "warm" in category:
            self.state.category = "warm"
        else:
            self.state.category = "cold"
        return self.state.category

    @listen("hot")
    def hot_outreach(self):
        llm = get_llm(0.7)
        file_writer = SafeFileWriterTool(output_dir=self.state.output_dir)
        agent = Agent(
            role="Sales Outreach Specialist",
            goal="Create and save personalized sales outreach emails",
            backstory="You write professional, personalized sales emails.",
            tools=[file_writer], llm=llm, verbose=False,
        )
        task = Task(
            description="""
    Create a personalized sales email using:

    Lead: {name}
    Business profile: {profile}

    Include:
    1. Professional subject line
    2. Relevant business observation
    3. How our services can help
    4. Clear call to action

    Save the complete email into a file named outreach_email.txt using the FileWriterTool.

    Return the generated email.
    """,
            expected_output="Personalized email draft saved in outreach_email.txt.",
            agent=agent,
        )
        result = Crew(agents=[agent], tasks=[task], verbose=False).kickoff(
            inputs={"name": self.state.name, "profile": self.state.profile}
        )
        self.state.action = result_text(result)
        return "Outreach email generated and saved."

    @listen("warm")
    def add_to_nurture(self):
        result = get_llm(0.7).call(
            messages=[{
                "role": "user",
                "content": (
                    "Generate 5 useful weekly business tips for this potential customer.\n\n"
                    f"Lead: {self.state.name}\nBusiness profile: {self.state.profile}\n\n"
                    "Focus on providing value and building trust."
                ),
            }]
        )
        self.state.action = str(result)
        return "Weekly nurture tips generated."

    @listen("cold")
    def cold_archive(self):
        self.state.action = "Lead archived. No further action."
        return self.state.action

    @listen(or_(hot_outreach, add_to_nurture, cold_archive))
    def log_lead(self):
        path = OUTPUT_DIR / "leads.csv"
        with _csv_lock:
            exists = path.exists()
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not exists:
                    writer.writerow(["Name", "Website", "Category", "Business Profile", "Action"])
                writer.writerow([
                    self.state.name, self.state.website, self.state.category,
                    self.state.profile, self.state.action,
                ])
        return "Lead qualification completed."


def lead_qualification_flow(text: str) -> str:
    match = URL_RE.search(text)
    if not match:
        raise UserInputError(
            "Send the company name and website, e.g. 'Acme Corp, https://acme.com'."
        )
    website = normalize_url(match.group(0))
    name = (text[:match.start()] + " " + text[match.end():])
    name = re.sub(r"\b(company|lead|name|website)\s*:", " ", name, flags=re.I)
    name = re.sub(r"^[\s,;:|\-]+|[\s,;:|\-]+$", "", name).strip()
    if not name:
        name = re.sub(r"^https?://(www\.)?", "", website).split("/")[0].split(".")[0].title()

    run_dir = new_run_dir("lead")
    flow = LeadQualificationFlow()
    flow.kickoff(inputs={"name": name, "website": website, "output_dir": str(run_dir)})
    s = flow.state
    return f"Lead: {s.name} ({s.website})\nCategory: {s.category.upper()}\n\n{s.action.strip()}"


# =============================================================================
# 10. Approval Report Flow
#
#   POST /agent10  -> Research Crew -> Writing Crew -> @human_feedback
#                     (FastAPI provider PAUSES the Flow and returns the draft)
#                        approved -> Publish Report (final.md)
#                        revise   -> Revision Crew -> Human Review Again
#                                    (repeats until approved)
#
#   The paused Flow is saved to SQLite (outputs/flow_states.db), so a later
#   POST to the same route can resume it:
#
#     1) input: "<topic> | <audience>"      (or "topic: ... audience: ...")
#        -> runs both crews, the Flow pauses, returns the draft + a flow id
#     2) input: "<flow id>: APPROVE"        -> publishes final.md, returns the report
#        input: "<flow id>: <your changes>" -> Revision Crew, new draft, paused again
#
#   The feedback text is turned into "approved" / "revise" by the LLM, exactly
#   as @human_feedback(emit=[...], llm=...) does in the notebook.
# =============================================================================

FLOW_PERSISTENCE = SQLiteFlowPersistence(str(OUTPUT_DIR / "flow_states.db"))

UUID_RE = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"


class FastAPIProvider(HumanFeedbackProvider):
    """Human-feedback provider for an HTTP API.

    Instead of blocking on input(), it raises HumanFeedbackPending. CrewAI then
    saves the Flow state and returns control to the route, which sends the draft
    back to the caller. The caller's next POST resumes the Flow.
    """

    def request_feedback(self, context, flow):
        raise HumanFeedbackPending(
            context=context,
            callback_info={"route": "/agent10", "flow_id": context.flow_id},
        )


class ReportState(BaseModel):
    topic: str = ""
    audience: str = ""
    research: str = ""
    final_report: str = ""
    output_dir: str = ""


def _research_crew(topic: str, audience: str) -> str:
    llm = get_llm(0.7)
    search_tool = DuckDuckGoSearchTool()

    researcher = Agent(
        role="Researcher", goal="Find relevant information about the given topic.",
        backstory="You are an experienced web researcher.",
        tools=[search_tool], llm=llm, verbose=False,
    )
    fact_checker = Agent(
        role="Fact Checker", goal="Verify the accuracy of researched information.",
        backstory="You carefully check facts and sources.",
        tools=[search_tool], llm=llm, verbose=False,
    )
    analyst = Agent(
        role="Research Analyst", goal="Organize research into useful insights.",
        backstory="You are skilled at analyzing information.", llm=llm, verbose=False,
    )

    research_task = Task(
        description=(
            "Research the topic: {topic}\nFocus on the target audience: {audience}.\n\n"
            "Find relevant facts, statistics, examples and sources."
        ),
        expected_output="Detailed research findings with source URLs.",
        agent=researcher,
    )
    fact_check_task = Task(
        description=(
            "Check the research findings for accuracy.\n"
            "Identify unsupported claims and verify important facts."
        ),
        expected_output="Verified research with reliable sources.",
        agent=fact_checker, context=[research_task],
    )
    analysis_task = Task(
        description=(
            "Organize the verified research into key findings, important points "
            "and useful insights."
        ),
        expected_output="Well-organized research summary.",
        agent=analyst, context=[fact_check_task],
    )
    crew = Crew(
        agents=[researcher, fact_checker, analyst],
        tasks=[research_task, fact_check_task, analysis_task],
        process=Process.sequential, verbose=False,
    )
    return result_text(crew.kickoff(inputs={"topic": topic, "audience": audience}))


def _writing_crew(topic: str, audience: str, research: str) -> str:
    writer = Agent(
        role="Report Writer", goal="Create a clear and professional report.",
        backstory="You are an expert report writer.", llm=get_llm(0.7), verbose=False,
    )
    task = Task(
        description=(
            "Write a professional report about {topic} for {audience}.\n\n"
            "Use the following research:\n{research}\n\n"
            "Include:\n1. Introduction\n2. Main findings\n3. Supporting facts and examples\n"
            "4. Conclusion\n5. References\n\nDo not invent facts or sources."
        ),
        expected_output="A complete, well-structured report.", agent=writer,
    )
    crew = Crew(agents=[writer], tasks=[task], verbose=False)
    return result_text(
        crew.kickoff(inputs={"topic": topic, "audience": audience, "research": research})
    )


def _revision_crew(draft: str, feedback: str) -> str:
    editor = Agent(
        role="Report Editor", goal="Improve the report according to human feedback.",
        backstory="You are an expert editor.", llm=get_llm(0.7), verbose=False,
    )
    task = Task(
        description=(
            "Revise the following report:\n\n{draft}\n\nHUMAN FEEDBACK:\n{feedback}\n\n"
            "Instructions:\n1. Apply every requested change.\n"
            "2. Add the requested examples and explanations.\n"
            "3. Preserve the existing report structure.\n"
            "4. Do not invent statistics or unsupported claims.\n"
            "5. Use only information supported by the research.\n"
            "6. Return the complete revised report."
        ),
        expected_output="A complete revised report incorporating all human feedback.", agent=editor,
    )
    crew = Crew(agents=[editor], tasks=[task], verbose=False)
    return result_text(crew.kickoff(inputs={"draft": draft, "feedback": feedback}))


class ApprovalReportFlow(Flow[ReportState]):

    @start()
    def collect_topic(self):
        return self.state.topic

    @listen(collect_topic)
    def do_research(self, topic):
        self.state.research = _research_crew(self.state.topic, self.state.audience)
        return self.state.research

    @listen(do_research)
    def write_report(self, research):
        return _writing_crew(self.state.topic, self.state.audience, research)

    # Human reviews both the first draft and every revised draft. The FastAPI
    # provider pauses the Flow here until the next POST brings the feedback.
    @human_feedback(
        message="Review the report. Type APPROVE or provide revision instructions.",
        emit=["approved", "revise"],
        llm=DEFAULT_MODEL,
        default_outcome="revise",
        provider=FastAPIProvider(),
    )
    @listen(or_("write_report", "revise_report"))
    def review_draft(self, draft):
        return draft

    # Revision Crew receives the actual human feedback, then back to review
    @listen("revise")
    def revise_report(self, result: HumanFeedbackResult):
        return _revision_crew(str(result.output), result.feedback)

    # Publish only after approval
    @listen("approved")
    def publish_report(self, result: HumanFeedbackResult):
        self.state.final_report = str(result.output)
        (Path(self.state.output_dir) / "final.md").write_text(
            self.state.final_report, encoding="utf-8"
        )
        return self.state.final_report


def _review_message(pending: HumanFeedbackPending) -> str:
    flow_id = pending.context.flow_id
    return (
        f"{pending.context.method_output}\n\n---\n"
        f"HUMAN REVIEW REQUIRED - the flow is paused (flow id: {flow_id})\n"
        f"To approve and publish, send input: {flow_id}: APPROVE\n"
        f"To request changes, send input: {flow_id}: <your revision instructions>"
    )


def _flow_output(flow: ApprovalReportFlow, result) -> str:
    if isinstance(result, HumanFeedbackPending):  # paused again, waiting for a human
        return _review_message(result)
    return (flow.state.final_report or str(result)).strip()


def approval_report_flow(text: str) -> str:
    # ---- the human's answer to a paused flow: "<flow id>: APPROVE / changes" --
    resume = re.match(rf"\s*({UUID_RE})\s*[:\-]?\s*(.*)", text, re.I | re.S)
    if resume:
        flow_id, feedback = resume.group(1).lower(), resume.group(2).strip()
        if not feedback:
            raise UserInputError(
                f"Add your feedback after the id, e.g. '{flow_id}: APPROVE' "
                f"or '{flow_id}: add more examples'."
            )
        try:
            flow = ApprovalReportFlow.from_pending(flow_id, FLOW_PERSISTENCE)
        except ValueError:
            raise UserInputError(f"No paused flow found for id '{flow_id}' (already approved?).")
        return _flow_output(flow, flow.resume(feedback))

    # ---- a new report: collect_topic -> research -> write -> pause for review --
    aud = re.search(r"audience\s*:\s*(.+)", text, re.I)
    if aud:
        audience = aud.group(1).strip()
        topic = re.sub(r"audience\s*:.+", "", text, flags=re.I | re.S)
        topic = re.sub(r"^\s*topic\s*:\s*", "", topic, flags=re.I).strip(" \n|,;")
    elif "|" in text:
        topic, audience = [p.strip() for p in text.split("|", 1)]
    else:
        topic, audience = text.strip(), "general readers"
    if not topic:
        raise UserInputError("Send a topic, e.g. 'AI in farming | agricultural entrepreneurs'.")

    flow = ApprovalReportFlow(persistence=FLOW_PERSISTENCE)
    result = flow.kickoff(
        inputs={"topic": topic, "audience": audience, "output_dir": str(new_run_dir("report10"))}
    )
    return _flow_output(flow, result)


# =============================================================================
# FastAPI app: POST /agent1 ... /agent10
# =============================================================================

app = FastAPI(
    title="CrewAI Projects API",
    description="10 CrewAI Crews and Flows behind POST /agent1 ... /agent10. "
                "Send {\"input\": \"...\"}, receive {\"output\": \"...\"}.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

AGENTS = {
    1: ("Blog Post Crew", blog_post_crew),
    2: ("Competitor Analysis Crew", competitor_analysis_crew),
    3: ("Meeting Notes Crew", meeting_notes_crew),
    4: ("Data Report Crew", data_report_crew),
    5: ("Customer Support Flow", customer_support_flow),
    6: ("Resume Screening Flow", resume_screening_flow),
    7: ("Bug Triage Flow", bug_triage_flow),
    8: ("Content Repurposing Flow", content_repurposing_flow),
    9: ("Lead Qualification Flow", lead_qualification_flow),
    10: ("Approval Report Flow", approval_report_flow),
}


def make_endpoint(number: int, title: str, handler):
    # A plain `def` (not async): FastAPI runs it in a worker thread, so a long
    # CrewAI run never blocks the server's event loop.
    def endpoint(body: AgentRequest) -> AgentResponse:
        text = body.input.strip()
        if not text:
            raise HTTPException(status_code=400, detail="`input` must not be empty.")
        try:
            return AgentResponse(output=handler(text))
        except UserInputError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            log.exception("agent%s failed", number)
            raise HTTPException(
                status_code=500, detail=f"agent{number} failed: {type(exc).__name__}: {exc}"
            )

    endpoint.__name__ = f"agent{number}"
    app.post(
        f"/agent{number}", response_model=AgentResponse, summary=f"{number}. {title}",
    )(endpoint)


for _number, (_title, _handler) in AGENTS.items():
    make_endpoint(_number, _title, _handler)


@app.get("/", include_in_schema=False)
def root():
    return {
        "status": "ok",
        "gemini_key_set": bool(os.getenv("GEMINI_API_KEY")),
        "routes": {f"/agent{n}": title for n, (title, _) in AGENTS.items()},
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
