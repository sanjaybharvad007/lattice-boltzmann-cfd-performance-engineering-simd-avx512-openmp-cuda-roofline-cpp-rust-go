// sweep: run a benchmark plan and collect one JSON line per execution.
//
//	sweep -plan plan.json -out bench.jsonl [-timeout 300s] [-summary mlups]
//
// The plan is {"repeats": N, "runs": [{"label": ..., "argv": [...], "tags": {...}}]}.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"time"
)

func main() {
	planPath := flag.String("plan", "", "the plan file (JSON)")
	outPath := flag.String("out", "", "where to write the records (JSON lines)")
	timeout := flag.Duration("timeout", 300*time.Second, "time limit for one execution")
	summary := flag.String("summary", "", "after running, print the median of this field per label")
	quiet := flag.Bool("quiet", false, "do not print progress")
	flag.Parse()
	if *planPath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: sweep -plan plan.json -out bench.jsonl [-timeout 300s] [-summary FIELD] [-quiet]")
		os.Exit(2)
	}
	data, err := os.ReadFile(*planPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "sweep:", err)
		os.Exit(2)
	}
	var plan Plan
	if err := json.Unmarshal(data, &plan); err != nil {
		fmt.Fprintln(os.Stderr, "sweep: the plan is not valid JSON:", err)
		os.Exit(2)
	}
	out, err := os.Create(*outPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "sweep:", err)
		os.Exit(2)
	}
	defer out.Close()
	var progress io.Writer
	if !*quiet {
		progress = os.Stderr
	}
	records, err := Execute(plan, *timeout, out, progress)
	if err != nil {
		fmt.Fprintln(os.Stderr, "sweep:", err)
		os.Exit(2)
	}
	failed := 0
	for _, r := range records {
		if r["ok"] != true {
			failed++
		}
	}
	if *summary != "" {
		for _, s := range Summarize(records, *summary) {
			fmt.Printf("%-40s median %10.3f  (min %.3f, max %.3f, %d runs)\n", s.Label, s.Median, s.Min, s.Max, s.Successes)
		}
	}
	if failed > 0 {
		fmt.Fprintf(os.Stderr, "sweep: %d of %d executions failed\n", failed, len(records))
		os.Exit(1)
	}
}
