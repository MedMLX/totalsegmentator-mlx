; Refute any violation of merge_part background preservation and later-part overwrite priority.
(set-logic QF_LIA)

(push)
(echo "Single merge_part step preserves background=0 and overwrites with nonzero global ID")
(declare-const before Int)
(declare-const local-id Int)
(declare-const max-id Int)
(declare-const mapped-id Int)
(assert (and (<= 0 before) (<= before 117)))
(assert (and (> max-id 0) (<= max-id 117)))
(assert (and (<= 0 local-id) (<= local-id max-id)))
(assert (ite (= local-id 0) (= mapped-id 0) (and (<= 1 mapped-id) (<= mapped-id 117))))

(define-fun after () Int (ite (= local-id 0) before mapped-id))
(assert (or (< after 0)
            (> after 117)
            (and (= local-id 0) (distinct after before))
            (and (> local-id 0) (distinct after mapped-id))
            (and (> before 0) (= after 0))))
(check-sat)
(pop)

(push)
(echo "Five-part merge picks the last nonzero part in order 1..5 and leaves 0 if all are zero")
(declare-const l1 Int)
(declare-const l2 Int)
(declare-const l3 Int)
(declare-const l4 Int)
(declare-const l5 Int)
(declare-const g1 Int)
(declare-const g2 Int)
(declare-const g3 Int)
(declare-const g4 Int)
(declare-const g5 Int)
(assert (and (<= 0 l1) (<= 0 l2) (<= 0 l3) (<= 0 l4) (<= 0 l5)))
(assert (ite (= l1 0) (= g1 0) (and (<= 1 g1) (<= g1 117))))
(assert (ite (= l2 0) (= g2 0) (and (<= 1 g2) (<= g2 117))))
(assert (ite (= l3 0) (= g3 0) (and (<= 1 g3) (<= g3 117))))
(assert (ite (= l4 0) (= g4 0) (and (<= 1 g4) (<= g4 117))))
(assert (ite (= l5 0) (= g5 0) (and (<= 1 g5) (<= g5 117))))

(define-fun step1 () Int (ite (= l1 0) 0 g1))
(define-fun step2 () Int (ite (= l2 0) step1 g2))
(define-fun step3 () Int (ite (= l3 0) step2 g3))
(define-fun step4 () Int (ite (= l4 0) step3 g4))
(define-fun step5 () Int (ite (= l5 0) step4 g5))

(define-fun last-nonzero () Int
  (ite (> l5 0) g5
    (ite (> l4 0) g4
      (ite (> l3 0) g3
        (ite (> l2 0) g2
          (ite (> l1 0) g1 0))))))

(assert (distinct step5 last-nonzero))
(check-sat)
(pop)
