package facex

import (
	"bufio"
	"encoding/csv"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
)

const (
	visitUnknown int64 = -1
	visitReview  int64 = -2
)

type VisitOutcomes struct {
	CorrectID       int `json:"correct_id"`
	WrongKnownID    int `json:"wrong_known_id"`
	UnknownGranted  int `json:"unknown_granted"`
	KnownRejected   int `json:"known_rejected"`
	UnknownRejected int `json:"unknown_rejected"`
	KnownReviewed   int `json:"known_reviewed"`
	UnknownReviewed int `json:"unknown_reviewed"`
}

type VisitComparison struct {
	Visits            int           `json:"visits"`
	Known             int           `json:"known"`
	Unknown           int           `json:"unknown"`
	Before            VisitOutcomes `json:"before"`
	After             VisitOutcomes `json:"after"`
	WrongRemoved      int           `json:"wrong_removed"`
	WrongIntroduced   int           `json:"wrong_introduced"`
	WrongBoth         int           `json:"wrong_both"`
	CorrectIDToReview int           `json:"correct_id_to_review"`
	// Keys describe the old outcome, then the new outcome. Absent pairs have count zero.
	Transitions map[string]map[string]int `json:"transitions"`
}

func (o *VisitOutcomes) record(expected, actual int64) (outcome string, wrong bool) {
	switch {
	case actual == visitReview && expected == visitUnknown:
		o.UnknownReviewed++
		return "unknown_reviewed", false
	case actual == visitReview:
		o.KnownReviewed++
		return "known_reviewed", false
	case actual == visitUnknown && expected == visitUnknown:
		o.UnknownRejected++
		return "unknown_rejected", false
	case actual == visitUnknown:
		o.KnownRejected++
		return "known_rejected", false
	case expected == visitUnknown:
		o.UnknownGranted++
		return "unknown_granted", true
	case actual != expected:
		o.WrongKnownID++
		return "wrong_known_id", true
	default:
		o.CorrectID++
		return "correct_id", false
	}
}

func visitLogValue(value string, roster bool) (int64, error) {
	if roster && value == "unknown" || !roster && value == "reject" {
		return visitUnknown, nil
	}
	if !roster && value == "review" {
		return visitReview, nil
	}
	id, err := strconv.ParseInt(value, 10, 64)
	if err != nil || id < 0 {
		return 0, fmt.Errorf("invalid ID or status %q", value)
	}
	return id, nil
}

func readVisitLog(r io.Reader, role string, add func(string, int64) error) error {
	if r == nil {
		return fmt.Errorf("facex: missing %s input", role)
	}
	roster := role == "roster"
	header := []string{"visit_id", "decision"}
	if roster {
		header[1] = "expected_id"
	}
	input := bufio.NewReader(r)
	if prefix, _ := input.Peek(3); string(prefix) == "\ufeff" {
		_, _ = input.Discard(3)
	}
	reader := csv.NewReader(input)
	reader.ReuseRecord = true
	fields, err := reader.Read()
	if err != nil {
		return fmt.Errorf("facex: %s header: %w", role, err)
	}
	if !slices.Equal(fields, header) {
		return fmt.Errorf("facex: %s requires header %s", role, strings.Join(header, ","))
	}
	for {
		fields, err = reader.Read()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return fmt.Errorf("%s: %w", role, err)
		}
		line, _ := reader.FieldPos(0)
		key := fields[0]
		if key == "" || key != strings.TrimSpace(key) {
			return fmt.Errorf("%s line %d: invalid visit ID", role, line)
		}
		id, err := visitLogValue(fields[1], roster)
		if err != nil {
			line, column := reader.FieldPos(1)
			return fmt.Errorf("%s line %d column %d: %w", role, line, column, err)
		}
		if err := add(key, id); err != nil {
			return fmt.Errorf("%s line %d: %w", role, line, err)
		}
	}
}

// CompareVisitLogs joins independent truth and two policy exports by visit_id.
// A wrong outcome is an automatic grant to the wrong or an unenrolled person.
// A rejected or reviewed visit never earns credit as a correct identification.
func CompareVisitLogs(roster, before, after io.Reader) (VisitComparison, error) {
	type visit struct {
		expected  int64
		decisions [2]int64
		seen      [2]bool
	}
	visits := make(map[string]visit)
	err := readVisitLog(roster, "roster", func(key string, id int64) error {
		if _, ok := visits[key]; ok {
			return fmt.Errorf("repeated visit %q", key)
		}
		visits[key] = visit{expected: id}
		return nil
	})
	if err != nil {
		return VisitComparison{}, err
	}
	if len(visits) == 0 {
		return VisitComparison{}, fmt.Errorf("facex: empty roster")
	}
	for i, log := range []struct {
		role  string
		input io.Reader
	}{{"before", before}, {"after", after}} {
		count := 0
		err := readVisitLog(log.input, log.role, func(key string, id int64) error {
			v, ok := visits[key]
			if !ok {
				return fmt.Errorf("visit %q outside the roster", key)
			}
			if v.seen[i] {
				return fmt.Errorf("repeated visit %q", key)
			}
			v.decisions[i] = id
			v.seen[i] = true
			visits[key] = v
			count++
			return nil
		})
		if err != nil {
			return VisitComparison{}, err
		}
		if count != len(visits) {
			missing := ""
			for key, v := range visits {
				if !v.seen[i] && (missing == "" || key < missing) {
					missing = key
				}
			}
			return VisitComparison{}, fmt.Errorf("facex: %s missing %d visits, first %q", log.role, len(visits)-count, missing)
		}
	}
	out := VisitComparison{Visits: len(visits), Transitions: make(map[string]map[string]int)}
	for _, v := range visits {
		expected, a, b := v.expected, v.decisions[0], v.decisions[1]
		if expected == visitUnknown {
			out.Unknown++
		} else {
			out.Known++
		}
		from, wasWrong := out.Before.record(expected, a)
		to, isWrong := out.After.record(expected, b)
		if out.Transitions[from] == nil {
			out.Transitions[from] = make(map[string]int)
		}
		out.Transitions[from][to]++
		switch {
		case wasWrong && isWrong:
			out.WrongBoth++
		case wasWrong:
			out.WrongRemoved++
		case isWrong:
			out.WrongIntroduced++
		}
		if from == "correct_id" && to == "known_reviewed" {
			out.CorrectIDToReview++
		}
	}
	return out, nil
}
