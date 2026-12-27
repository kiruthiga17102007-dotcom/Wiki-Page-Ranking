
from flask import Flask, render_template, request
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_FILE = os.path.join(
    BASE_DIR, "..", "output", "iteration-10", "part-r-00000"
)

def load_pagerank():
    results = []

    with open(RESULT_FILE, "r") as file:
        for line in file:
            parts = line.strip().split("\t")

            if len(parts) != 2:
                continue

            node_id = parts[0]
            rank = float(parts[1].split("|")[0])

            results.append({
                "node": node_id,
                "score": rank
            })

    results.sort(key=lambda item: item["score"], reverse=True)

    for position, item in enumerate(results, start=1):
        item["position"] = position

    return results


@app.route("/", methods=["GET", "POST"])
def home():
    results = load_pagerank()
    search_result = None
    query = ""

    if request.method == "POST":
        query = request.form.get("node_id", "").strip()

        for item in results:
            if item["node"] == query:
                search_result = item
                break

    top10 = results[:10]

    return render_template(
        "index.html",
        top10=top10,
        search_result=search_result,
        query=query,
        total_nodes=len(results)
    )


if __name__ == "__main__":
    app.run(debug=True)
