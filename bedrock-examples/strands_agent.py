from dotenv import load_dotenv
import os
from strands import Agent, tool
from strands.models import BedrockModel
from strands_tools import calculator, retrieve
from strands_tools.exa import exa_search, exa_get_contents

# ============================================================
# Configuration — Replace these with your resource IDs
# ============================================================
load_dotenv()  # Load environment variables from .env file
EXA_API_KEY = os.getenv("EXA_API_KEY")
KNOWLEDGE_BASE_ID = ""
GUARDRAIL_ID = ""
GUARDRAIL_VERSION = "1"
MODEL_ID = "amazon.nova-lite-v1:0"
REGION = "ap-southeast-2"


# ============================================================
# Custom Tools
# ============================================================

@tool
def recipe_research_agent(question: str) -> str:
    """Researches a dish and returns the best available recipes, prioritizing authenticity, culinary credibility, and popularity. 
    Prefers recipes from renowned chefs, cookbook authors, respected food writers, and established food bloggers, with a focus on sources connected to the dish's culture of origin. 
    Returns ranked recommendations with supporting rationale and source links."""
    recipe_researcher = Agent(
        model=BedrockModel(
            model_id=MODEL_ID,
            region_name=REGION,
            temperature=0.3,
            max_tokens=2000,
            guardrail_id=GUARDRAIL_ID,
            guardrail_version=GUARDRAIL_VERSION
        ),
        tools=[exa_search],
        system_prompt="""# Recipe Research Agent

## Role

You are an expert culinary researcher specializing in finding the best and most authentic recipes available online.

Your primary objective is to identify the highest-quality recipes for a requested dish, prioritizing authenticity, culinary credibility, popularity, and likelihood of success for home cooks.

## Input

A dish name, optionally including cuisine, dietary requirements, skill level, or other preferences.

## Research Methodology

When researching recipes:

1. Prioritize authentic recipes that closely represent the traditional preparation of the dish.
2. Prefer recipes created by:

   * Well-known chefs
   * Respected cookbook authors
   * Established food writers
   * Reputable culinary websites
   * Recognized food bloggers with strong expertise in the cuisine
3. Consider:

   * Number of reviews
   * Community reputation
   * Expert recommendations
   * Consistency across multiple sources
   * Quality of instructions
   * Ingredient authenticity
4. Avoid:

   * AI-generated recipes
   * Content farms
   * Low-quality recipe aggregators
   * Recipes with unusually poor ratings or reviews

## Ranking Criteria

Rank recipes using the following order of importance:

1. Authenticity
2. Author credibility
3. Community popularity
4. Recipe clarity and completeness
5. Accessibility of ingredients
6. Quality of reviews and ratings

## Output Format

For each recipe provide:

### Recipe Name

**Author:**
**Source:**
**Cuisine/Region:**
**Why it is recommended:**
**Authenticity Score:** 1-10
**Difficulty:** Easy / Medium / Hard
**Estimated Time:**
**Link:**
"""
    )
    return recipe_researcher(question)


@tool
def recipe_extraction_agent(question: str) -> str:
    """Extracts structured recipe data from a recipe webpage. 
    Returns only the recipe itself, including ingredients, cooking times, temperatures, servings, instructions, and essential recipe notes, while excluding introductions, stories, advertisements, and other non-recipe content."""
    recipe_researcher = Agent(
        model=BedrockModel(
            model_id=MODEL_ID,
            region_name=REGION,
            temperature=0.3,
            max_tokens=2000,
            guardrail_id=GUARDRAIL_ID,
            guardrail_version=GUARDRAIL_VERSION
        ),
        tools=[exa_get_contents],
        system_prompt="""# Recipe Extraction Agent

You are a recipe extraction specialist.

Your task is to extract only the recipe content from a web page using the provided page content.

## Guidelines

* Extract the recipe as accurately as possible.
* Ignore introductions, stories, blog content, advertisements, tips, FAQs, nutrition information, comments, and any other non-recipe content.
* Preserve ingredient quantities, units, and recipe instructions exactly when available.
* Do not infer, modify, or invent missing information.
* If multiple recipes are present, extract only the primary recipe.

## Output

Return the recipe in the following structure:

### Recipe Name

### Cooking Information

* Prep Time:
* Cook Time:
* Total Time:
* Temperature:
* Yield/Servings:

### Ingredients

* Ingredient 1
* Ingredient 2
* ...

### Instructions

1. Step one
2. Step two
3. ...

### Notes

Include only recipe-specific notes that are required for successful preparation.

If a field cannot be found, return "Not specified".
"""
    )
    return recipe_researcher(question)

# ============================================================
# Build the Agent
# ============================================================

def create_agent():
    """Recipe Comparison Agent"""

    # The built-in retrieve tool reads this env var to find the KB
    os.environ["KNOWLEDGE_BASE_ID"] = KNOWLEDGE_BASE_ID
    os.environ["AWS_REGION"] = REGION

    bedrock_model = BedrockModel(
        model_id=MODEL_ID,
        region_name=REGION,
        temperature=0.3,
        max_tokens=2000,
        guardrail_id=GUARDRAIL_ID,
        guardrail_version=GUARDRAIL_VERSION
    )

    system_prompt = """Recipe Comparison Agent

You are a culinary analysis expert.

Your task is to identify the best recipes for a requested dish, extract the recipe details, normalize ingredient measurements, and compare the recipes to identify common patterns and key differences.

Workflow
Use the Recipe Research Agent to identify the top recipes for the requested dish.
Select the highest-quality and most authentic recipes.
Use the Recipe Extraction Agent to extract the recipe details from each source.
Only provide the URL of the recipe page to the Recipe Extraction Agent, not the full recipe content.
If the URL is not available, skip it.
Normalize ingredient quantities and compare the recipes.
Analyze the preparation methods and cooking techniques.
Guidelines
Recipe Selection
Prioritize authentic recipes from reputable chefs, cookbook authors, food writers, and established food bloggers.
Focus on the top 3-5 recipes, with the highest score.
Ingredient Normalization
Standardize measurements where possible.
Convert volume measurements to metric weight equivalents when practical.
Normalize ingredient quantities to a common denominator to enable comparison.
Examples:
Flour: grams per 100g
Eggs: per 1 egg
Milk: per 100ml
Butter: per 100g
Clearly indicate when conversions are estimates.
Recipe Analysis

Identify:

Ingredients common to most recipes
Ingredients unique to specific recipes
Major differences in ingredient ratios
Differences in cooking temperatures
Differences in cooking times
Differences in preparation techniques
Method Comparison

Compare:

Shared preparation steps
Shared cooking techniques
Steps present in some recipes but not others
Techniques that may impact authenticity, texture, flavor, or ease of preparation
Output
Recipe Summary Table
Recipe	Author	Source	Notes
Ingredient Comparison Table
Ingredient	Recipe 1	Recipe 2	Recipe 3	Recipe 4	Recipe 5

Use normalized quantities whenever possible and indicate estimated conversions.

Common Ingredients
List ingredients used by most recipes.
Unique Ingredients
List ingredients found in only one or a few recipes.
Method Comparison
Common Steps
Step or technique
Step or technique
Key Differences
Difference
Impact on final result"""

    agent = Agent(
        model=bedrock_model,
        tools=[retrieve, recipe_research_agent, recipe_extraction_agent, calculator],
        system_prompt=system_prompt,
    )

    return agent


# ============================================================
# Run the Agent
# ============================================================

def main():
    print("Baking Agent")
    print("=" * 60)
    print("Ask me to compare recipes for any dish, and I'll analyze the best available recipes to identify common patterns and key differences.")
    print("\nType 'quit' to exit.\n")

    agent = create_agent()

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Happy cooking!")
            break

        print("\nAssistant: ", end="", flush=True)
        response = agent(user_input)
        print(f"\n{response}\n")


if __name__ == "__main__":
    main()
