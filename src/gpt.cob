      *> ---------------------------------------------------------------
      *> GPT-CHAR: minimal character-level GPT inference engine in COBOL.
      *>
      *> COBOL owns: token-embedding gather, layer orchestration, layer
      *> norm, QKV split + head reshape, causal masking, softmax, head
      *> merge, output projection, MLP + GELU, residual adds, KV cache,
      *> sampling, and the generation loop.
      *>
      *> The C shim exposes only MLX tensor primitives / memory / device.
      *> No Python anywhere in the inference path.
      *> ---------------------------------------------------------------
       IDENTIFICATION DIVISION.
       PROGRAM-ID. GPTCHAR.

       ENVIRONMENT DIVISION.
       CONFIGURATION SECTION.
       INPUT-OUTPUT SECTION.
       FILE-CONTROL.
           SELECT WFILE ASSIGN TO "data/weights.idx"
               ORGANIZATION IS LINE SEQUENTIAL.
           SELECT PFILE ASSIGN TO "data/prompt.txt"
               ORGANIZATION IS LINE SEQUENTIAL.
           SELECT CFILE ASSIGN TO "data/gen.cfg"
               ORGANIZATION IS LINE SEQUENTIAL.


       DATA DIVISION.
       FILE SECTION.
       FD WFILE.
       01 WF-REC   PIC X(120).
       FD PFILE.
       01 PF-REC   PIC X(256).
       FD CFILE.
       01 CF-REC   PIC X(120).


       WORKING-STORAGE SECTION.
      *> ---- model geometry (must match exported weights) ----
       78 D-NEMBD   VALUE 64.
       78 D-NHEAD   VALUE 4.
       78 D-HDIM    VALUE 16.
       78 D-NLAYER  VALUE 2.
       78 D-VOCAB   VALUE 65.
       78 D-BLOCK   VALUE 64.
       78 D-MLP     VALUE 256.

      *> ---- shim scalars ----
       01 WS-GPU     PIC S9(9)  COMP-5 VALUE 1.
       01 WS-ONE     PIC S9(9)  COMP-5 VALUE 1.
       01 WS-ZERO    PIC S9(9)  COMP-5 VALUE 0.
       01 WS-AX1     PIC S9(9)  COMP-5 VALUE 1.
       01 WS-AX2     PIC S9(9)  COMP-5 VALUE 2.
       01 WS-ND      PIC S9(9)  COMP-5.
       01 ND-2D      PIC S9(9)  COMP-5 VALUE 2.
       01 ND-3D      PIC S9(9)  COMP-5 VALUE 3.
       01 WS-NUM     PIC S9(18) COMP-5.
       01 WS-EPS     COMP-2 VALUE 0.00001.
       01 WS-HALF    COMP-2 VALUE 0.5.
       01 WS-ONEVAL  COMP-2 VALUE 1.0.
       01 WS-GELU-K  COMP-2 VALUE 0.7978845608028654.
       01 WS-GELU-A  COMP-2 VALUE 0.044715.
       01 WS-SCALE   COMP-2 VALUE 0.25.
       01 WS-DEV     PIC S9(18) COMP-5.
       01 WS-MEM     PIC S9(18) COMP-5.

      *> ---- weight handles (slot order fixed by data/weights.idx) ----
       01 WS-W       PIC S9(18) COMP-5 OCCURS 24 TIMES.
       01 WS-NW      PIC S9(9)  COMP-5 VALUE 0.
       01 WS-WB      PIC S9(9)  COMP-5.
       01 WS-SLOT    PIC S9(9)  COMP-5.

      *> ---- KV cache per layer: (NP, NH, HD) ----
       01 WS-KC      PIC S9(18) COMP-5 OCCURS 4 TIMES.
       01 WS-VC      PIC S9(18) COMP-5 OCCURS 4 TIMES.

      *> ---- live tensor handles ----
       01 WS-EMB     PIC S9(18) COMP-5.
       01 WS-X       PIC S9(18) COMP-5.
       01 WS-H       PIC S9(18) COMP-5.
       01 WS-QKV     PIC S9(18) COMP-5.
       01 WS-Q       PIC S9(18) COMP-5.
       01 WS-KA      PIC S9(18) COMP-5.
       01 WS-VA      PIC S9(18) COMP-5.
       01 WS-SC      PIC S9(18) COMP-5.
       01 WS-PR      PIC S9(18) COMP-5.
       01 WS-AT      PIC S9(18) COMP-5.
       01 WS-LOGA    PIC S9(18) COMP-5.
       01 WS-C1      PIC S9(18) COMP-5.
       01 KEPS      PIC S9(18) COMP-5.
       01 KSCALE    PIC S9(18) COMP-5.
       01 KHALF     PIC S9(18) COMP-5.
       01 KONE      PIC S9(18) COMP-5.
       01 KGELUA    PIC S9(18) COMP-5.
       01 KGELUK    PIC S9(18) COMP-5.
       01 WS-C2      PIC S9(18) COMP-5.
       01 WS-CH      PIC S9(18) COMP-5.
       01 WS-Z       PIC S9(18) COMP-5 OCCURS 12 TIMES.

      *> ---- shape buffers (trailing dims unused) ----
       01 SH-TD.
          05 SH-TD-D  PIC S9(9) COMP-5 OCCURS 4 TIMES.
       01 SH-QK.
          05 SH-QK-D  PIC S9(9) COMP-5 OCCURS 4 TIMES.
       01 SH-QKT.
          05 SH-QKT-D PIC S9(9) COMP-5 OCCURS 4 TIMES.
       01 SH-VT.
          05 SH-VT-D  PIC S9(9) COMP-5 OCCURS 4 TIMES.
       01 SH-LD.
          05 SH-LD-D  PIC S9(9) COMP-5 OCCURS 4 TIMES.

      *> ---- permutation constants ----
       01 PM-102.
          05 PM-102-D PIC S9(9) COMP-5 VALUE 1.
          05 PM-102-E PIC S9(9) COMP-5 VALUE 0.
          05 PM-102-F PIC S9(9) COMP-5 VALUE 2.
       01 PM-120.
          05 PM-120-D PIC S9(9) COMP-5 VALUE 1.
          05 PM-120-E PIC S9(9) COMP-5 VALUE 2.
          05 PM-120-F PIC S9(9) COMP-5 VALUE 0.

      *> ---- slice triples ----
       01 SL-ST.
          05 SL-ST-D PIC S9(9) COMP-5 OCCURS 4 TIMES.
       01 SL-SP.
          05 SL-SP-D PIC S9(9) COMP-5 OCCURS 4 TIMES.
       01 SL-SD.
          05 SL-SD-D PIC S9(9) COMP-5 VALUE 1 OCCURS 4 TIMES.

      *> ---- host activation buffers ----
       01 WS-WTE-F  COMP-1 OCCURS 4160 TIMES.
       01 WS-OUT-F  COMP-1 OCCURS 4160 TIMES.
       01 WS-ROW-F  COMP-1 OCCURS 65 TIMES.
       01 WS-EMB-F  COMP-1 OCCURS 64 TIMES.
       01 WS-EMB-G.
          05 WS-EMB-V COMP-1 OCCURS 4096 TIMES.
       01 WS-PROBS  COMP-2 OCCURS 65 TIMES.

      *> ---- text state ----
       01 WS-CHARS   PIC X(65) VALUE X"0A20212426272C2D2E333A3B3F4142434445464748494A4B4C4D4E4F505152535455565758595A6162636465666768696A6B6C6D6E6F707172737475767778797A".
       01 WS-STOI    PIC S9(9) COMP-5 OCCURS 256 TIMES.
       01 WS-TOK     PIC S9(9) COMP-5 OCCURS 128 TIMES.
       01 WS-OUTTXT.
          05 WS-OUTCH PIC X OCCURS 200 TIMES.
       01 WS-PROMPT  PIC X(256).
       01 WS-PLEN    PIC S9(9) COMP-5.
       01 WS-T       PIC S9(9) COMP-5.
       01 WS-NP      PIC S9(9) COMP-5.
       01 WS-TC      PIC S9(9) COMP-5.
       01 WS-NGEN    PIC S9(9) COMP-5.
       01 WS-MODE    PIC X.
       01 CF-NGEN    PIC X(8).
       01 CF-TEMP    PIC X(8).
       01 CF-SEED    PIC X(12).
       01 CF-MODE    PIC X.
       01 WS-TCFG    COMP-2.
       01 WS-TSUM    COMP-2.
       01 WS-CUM     COMP-2.
       01 WS-URAND   COMP-2.
       01 WS-SEED    PIC S9(18) COMP-5.
       01 WS-LCG     PIC S9(18) COMP-5.
       01 WS-I       PIC S9(9) COMP-5.
       01 WS-J       PIC S9(9) COMP-5.
       01 WS-GL      PIC S9(9) COMP-5.
       01 WS-SAVE    PIC S9(9) COMP-5.
       01 WS-DBSAVE  PIC X.
       01 WS-SI      PIC S9(9) COMP-5.
       01 WS-C       PIC S9(9) COMP-5.
       01 WS-IDX     PIC S9(9) COMP-5.
       01 WS-BEST    PIC S9(9) COMP-5.
       01 WS-BESTV   COMP-1.
       01 WS-EOF     PIC X VALUE "N".
       01 WS-ERR     PIC X VALUE "N".

      *> ---- weight index parsing ----
       01 WF-NAME   PIC X(20).
       01 WF-OFF    PIC X(20).
       01 WF-ND     PIC X(4).
       01 WF-D1     PIC X(6).
       01 WF-D2     PIC X(6).
       01 WF-D3     PIC X(6).
       01 WS-LSH.
          05 WS-LSH-D PIC S9(9) COMP-5 OCCURS 4 TIMES.
       01 WS-OFFB   PIC S9(18) COMP-5.
       01 WS-PATH.
          05 WS-PATH-S PIC X(32) VALUE "data/weights.bin".
          05 WS-PATH-N PIC X VALUE LOW-VALUE.
       01 WS-TXTPATH.
          05 WS-TXTNAME PIC X(32) VALUE "results/cobol_text.txt".
          05 FILLER     PIC X VALUE LOW-VALUE.
       01 WS-OUTPATH.
          05 WS-OUTNAME PIC X(32) VALUE "results/cobol_logits.f32".
          05 FILLER     PIC X VALUE LOW-VALUE.

      *> ---- clock ----
       01 WS-T0     PIC S9(18) COMP-5.
       01 WS-T1     PIC S9(18) COMP-5.
       01 WS-T2     PIC S9(18) COMP-5.
       01 WS-T3     PIC S9(18) COMP-5.
       01 WS-PF     PIC S9(18) COMP-5.
       01 WS-WROTE  PIC S9(18) COMP-5.
       01 WS-GENUS  PIC S9(18) COMP-5.
       01 WS-DBG    PIC X VALUE "N".
       01 WS-DBGFLAG PIC X VALUE "N".
       01 WS-ENVDEV PIC X(8) VALUE SPACES.
       01 WS-ENV    PIC X(8).
       01 WS-DBGH   PIC S9(18) COMP-5.
       01 WS-DBGF-B COMP-1 OCCURS 4160 TIMES.
       01 WS-DBPATH.
          05 WS-DBNAME PIC X(32) VALUE "results/d_x.f32".
          05 FILLER    PIC X VALUE LOW-VALUE.
       01 WS-DBGF   PIC X VALUE "Y".

       PROCEDURE DIVISION.
       0000-MAIN.
           ACCEPT WS-ENV FROM ENVIRONMENT "GPT_DEBUG"
           ACCEPT WS-ENVDEV FROM ENVIRONMENT "GPT_DEVICE"
           IF WS-ENV(1:1) NOT = SPACE
              MOVE "Y" TO WS-DBGFLAG
           END-IF
           PERFORM 1000-INIT
           PERFORM 2000-LOAD-WEIGHTS
           PERFORM 3000-READ-PROMPT
           PERFORM 3500-WARMUP
           PERFORM 4000-PREFILL
           PERFORM 5000-GENERATE
           PERFORM 9000-CLEANUP
           STOP RUN.

       1000-INIT.
           IF WS-ENVDEV(1:3) = "cpu"
              MOVE 0 TO WS-GPU
           END-IF
           CALL "shim_init" USING WS-GPU
           CALL "shim_device_type" USING WS-DEV
           CALL "shim_mem_clear"
           DISPLAY "device=" WS-DEV " (1=GPU)"
           PERFORM VARYING WS-I FROM 1 BY 1 UNTIL WS-I > 24
              MOVE 0 TO WS-W(WS-I)
           END-PERFORM
           PERFORM VARYING WS-I FROM 1 BY 1 UNTIL WS-I > 4
              MOVE 0 TO WS-KC(WS-I)
              MOVE 0 TO WS-VC(WS-I)
           END-PERFORM
           MOVE 0 TO WS-X WS-H WS-QKV WS-Q WS-KA WS-VA
                     WS-SC WS-PR WS-AT WS-LOGA WS-EMB WS-C1 WS-C2 WS-CH
           PERFORM VARYING WS-I FROM 1 BY 1 UNTIL WS-I > 12
              MOVE 0 TO WS-Z(WS-I)
           END-PERFORM
           CALL "shim_const_f32" USING KEPS WS-EPS
           CALL "shim_const_f32" USING KSCALE WS-SCALE
           CALL "shim_const_f32" USING KHALF WS-HALF
           CALL "shim_const_f32" USING KONE WS-ONEVAL
           CALL "shim_const_f32" USING KGELUA WS-GELU-A
           CALL "shim_const_f32" USING KGELUK WS-GELU-K
           PERFORM VARYING WS-I FROM 1 BY 1 UNTIL WS-I > 256
              MOVE -1 TO WS-STOI(WS-I)
           END-PERFORM
           PERFORM VARYING WS-I FROM 1 BY 1 UNTIL WS-I > D-VOCAB
              COMPUTE WS-C = FUNCTION ORD(WS-CHARS(WS-I:1))
              MOVE WS-I TO WS-STOI(WS-C + 1)
           END-PERFORM
      *> generation config
           MOVE 40 TO WS-NGEN
           MOVE 0.0 TO WS-TCFG
           MOVE 12345 TO WS-SEED
           MOVE "g" TO WS-MODE
           OPEN INPUT CFILE
           READ CFILE AT END CONTINUE
              NOT AT END UNSTRING CF-REC DELIMITED BY ALL SPACE
                 INTO CF-NGEN CF-TEMP CF-SEED CF-MODE
           END-READ
           IF CF-NGEN NOT = SPACES
              MOVE FUNCTION NUMVAL(CF-NGEN) TO WS-NGEN
              MOVE FUNCTION NUMVAL(CF-TEMP) TO WS-TCFG
              MOVE FUNCTION NUMVAL(CF-SEED) TO WS-SEED
              MOVE CF-MODE TO WS-MODE
           END-IF
           CLOSE CFILE
           DISPLAY "ngen=" WS-NGEN " temp=" WS-TCFG " seed=" WS-SEED
                   " mode=" WS-MODE
           IF WS-DBGFLAG = "Y"
              IF WS-ENV(1:1) = "2"
                 MOVE "2" TO WS-DBG
              ELSE
                 MOVE "Y" TO WS-DBG
              END-IF
           END-IF
           .

       2000-LOAD-WEIGHTS.
           OPEN INPUT WFILE
           MOVE "N" TO WS-EOF
           PERFORM UNTIL WS-EOF = "Y"
              READ WFILE AT END MOVE "Y" TO WS-EOF
              END-READ
              IF WS-EOF = "N"
                 MOVE SPACES TO WF-NAME WF-OFF WF-ND WF-D1 WF-D2 WF-D3
                 UNSTRING WF-REC DELIMITED BY ALL SPACE
                    INTO WF-NAME WF-OFF WF-ND WF-D1 WF-D2 WF-D3
                 ADD 1 TO WS-NW
                 MOVE FUNCTION NUMVAL(WF-OFF) TO WS-OFFB
                 MOVE FUNCTION NUMVAL(WF-ND) TO WS-ND
                 MOVE 1 TO WS-LSH-D(1) WS-LSH-D(2) WS-LSH-D(3)
                 WS-LSH-D(4)
                 IF WF-D1 NOT = SPACES
                    MOVE FUNCTION NUMVAL(WF-D1) TO WS-LSH-D(1)
                 END-IF
                 IF WF-D2 NOT = SPACES
                    MOVE FUNCTION NUMVAL(WF-D2) TO WS-LSH-D(2)
                 END-IF
                 IF WF-D3 NOT = SPACES
                    MOVE FUNCTION NUMVAL(WF-D3) TO WS-LSH-D(3)
                 END-IF
                 CALL "shim_load_f32" USING WS-W(WS-NW) WS-PATH
                      WS-OFFB WS-ND WS-LSH-D(1)
                 IF WS-W(WS-NW) = 0
                    DISPLAY "weight load failed: " WF-NAME
                    MOVE "Y" TO WS-ERR
                 END-IF
                 DISPLAY "w " WS-NW " " WF-NAME " nd=" WS-ND
                    " d=" WS-LSH-D(1) " " WS-LSH-D(2) " " WS-LSH-D(3)
              END-IF
           END-PERFORM
           CLOSE WFILE
           IF WS-ERR = "Y" STOP RUN END-IF
           IF WS-NW NOT = 22
              DISPLAY "expected 22 weight tensors, got " WS-NW
              STOP RUN
           END-IF
           CALL "shim_to_f32" USING WS-NUM WS-W(1) WS-WTE-F(1)
           DISPLAY "wte host elements=" WS-NUM
           .

       3000-READ-PROMPT.
           MOVE SPACES TO WS-PROMPT
           OPEN INPUT PFILE
           READ PFILE AT END CONTINUE
              NOT AT END MOVE PF-REC TO WS-PROMPT
           END-READ
           CLOSE PFILE
           MOVE 0 TO WS-PLEN
           PERFORM VARYING WS-I FROM 256 BY -1
                   UNTIL WS-I < 1 OR WS-PROMPT(WS-I:1) NOT = SPACE
              CONTINUE
           END-PERFORM
           MOVE WS-I TO WS-PLEN
           IF WS-PLEN < 1
              DISPLAY "empty prompt"
              STOP RUN
           END-IF
           IF WS-PLEN > D-BLOCK - 8
              DISPLAY "prompt too long: " WS-PLEN
              STOP RUN
           END-IF
           PERFORM VARYING WS-I FROM 1 BY 1 UNTIL WS-I > WS-PLEN
              COMPUTE WS-C = FUNCTION ORD(WS-PROMPT(WS-I:1))
              MOVE WS-STOI(WS-C + 1) TO WS-IDX
              IF WS-IDX < 1
                 DISPLAY "unknown char in prompt at " WS-I
                 STOP RUN
              END-IF
              MOVE WS-IDX TO WS-TOK(WS-I)
           END-PERFORM
           DISPLAY "prompt=[" WS-PROMPT(1:WS-PLEN) "] len=" WS-PLEN
           .


       3100-BUILD-EMB.
      *> COBOL-owned embedding gather: rows of wte for tokens 1..T
           PERFORM VARYING WS-I FROM 1 BY 1 UNTIL WS-I > WS-T
              COMPUTE WS-C = (WS-TOK(WS-I) - 1) * D-NEMBD
              COMPUTE WS-IDX = (WS-I - 1) * D-NEMBD
              PERFORM VARYING WS-J FROM 1 BY 1 UNTIL WS-J > D-NEMBD
                 MOVE WS-WTE-F(WS-C + WS-J) TO WS-EMB-V(WS-IDX + WS-J)
              END-PERFORM
           END-PERFORM
           MOVE WS-T TO SH-TD-D(1)
           MOVE D-NEMBD TO SH-TD-D(2)
           CALL "shim_new_f32" USING WS-EMB WS-EMB-G ND-2D SH-TD-D(1)
           IF WS-EMB = 0
              DISPLAY "embedding tensor creation failed"
              STOP RUN
           END-IF
           .

       3500-WARMUP.
           MOVE WS-DBG TO WS-DBSAVE
           MOVE "N" TO WS-DBG
           MOVE WS-TOK(1) TO WS-SAVE
           MOVE 1 TO WS-T
           MOVE 1 TO WS-TOK(1)
           PERFORM 3100-BUILD-EMB
           MOVE 0 TO WS-NP
           PERFORM 6000-FORWARD
           CALL "shim_eval" USING WS-H
           CALL "shim_sync"
           PERFORM VARYING WS-I FROM 1 BY 1 UNTIL WS-I > 4
              MOVE 0 TO WS-KC(WS-I)
              MOVE 0 TO WS-VC(WS-I)
           END-PERFORM
           MOVE WS-DBSAVE TO WS-DBG
           MOVE WS-SAVE TO WS-TOK(1)
           .

       4000-PREFILL.
           MOVE WS-PLEN TO WS-T
           PERFORM 3100-BUILD-EMB
           MOVE 0 TO WS-NP
           CALL "shim_now" USING WS-T0
           PERFORM 6000-FORWARD
           CALL "shim_eval" USING WS-H
           CALL "shim_sync"
           CALL "shim_now" USING WS-T1
           COMPUTE WS-PF = WS-T1 - WS-T0
           DISPLAY "prefill_us=" WS-PF
           CALL "shim_to_f32" USING WS-NUM WS-LOGA WS-OUT-F(1)
           DISPLAY "logits_elements=" WS-NUM
           CALL "shim_write_f32" USING WS-WROTE WS-OUTPATH WS-OUT-F(1) WS-NUM
           DISPLAY "logits_written=" WS-WROTE
           .

       5000-GENERATE.
           IF WS-DBG NOT = "2"
              MOVE "N" TO WS-DBG
           END-IF
           CALL "shim_to_f32" USING WS-NUM WS-H WS-ROW-F(1)
           PERFORM 7000-SAMPLE
           MOVE WS-BEST TO WS-IDX
           MOVE 1 TO WS-GL
           MOVE WS-CHARS(WS-IDX:1) TO WS-OUTCH(WS-GL)
           MOVE WS-T TO WS-NP
           CALL "shim_now" USING WS-T2
           PERFORM VARYING WS-GL FROM 2 BY 1 UNTIL WS-GL > WS-NGEN
              MOVE 1 TO WS-T
              MOVE WS-IDX TO WS-TOK(1)
              PERFORM 3100-BUILD-EMB
              PERFORM 6000-FORWARD
              IF WS-DBG = "2"
                 MOVE "results/d_dec1.f32" TO WS-DBNAME
                 MOVE WS-H TO WS-DBGH
                 PERFORM 8000-DUMP
                 MOVE "N" TO WS-DBG
              END-IF
              CALL "shim_to_f32" USING WS-NUM WS-H WS-ROW-F(1)
              PERFORM 7000-SAMPLE
              MOVE WS-BEST TO WS-IDX
              MOVE WS-CHARS(WS-IDX:1) TO WS-OUTCH(WS-GL)
              ADD 1 TO WS-NP
              IF WS-NP >= D-BLOCK
                 EXIT PERFORM
              END-IF
           END-PERFORM
           CALL "shim_sync"
           CALL "shim_now" USING WS-T3
           COMPUTE WS-GENUS = WS-T3 - WS-T2
           DISPLAY "gen_us=" WS-GENUS
           DISPLAY "ngen_done=" WS-NGEN
           DISPLAY "--- generated text ---"
           DISPLAY WS-OUTTXT(1:WS-NGEN)
           CALL "shim_write_text" USING WS-WROTE WS-TXTPATH WS-OUTTXT WS-NGEN
           .

       7000-SAMPLE.
      *> WS-ROW-F = logits of the newest position; writes WS-BEST (1-based id)
           MOVE 1 TO WS-BEST
           MOVE WS-ROW-F(1) TO WS-BESTV
           PERFORM VARYING WS-SI FROM 2 BY 1 UNTIL WS-SI > D-VOCAB
              IF WS-ROW-F(WS-SI) > WS-BESTV
                 MOVE WS-ROW-F(WS-SI) TO WS-BESTV
                 MOVE WS-SI TO WS-BEST
              END-IF
           END-PERFORM
           IF WS-TCFG <= 0.0
              EXIT PARAGRAPH
           END-IF
      *> temperature softmax + categorical draw, all in COBOL
           MOVE 0.0 TO WS-TSUM
           PERFORM VARYING WS-SI FROM 1 BY 1 UNTIL WS-SI > D-VOCAB
              COMPUTE WS-PROBS(WS-SI) =
                 FUNCTION EXP((WS-ROW-F(WS-SI) - WS-BESTV) / WS-TCFG)
              ADD WS-PROBS(WS-SI) TO WS-TSUM
           END-PERFORM
           PERFORM VARYING WS-SI FROM 1 BY 1 UNTIL WS-SI > D-VOCAB
              DIVIDE WS-TSUM INTO WS-PROBS(WS-SI)
           END-PERFORM
           COMPUTE WS-LCG = FUNCTION MOD(WS-SEED * 1103515245 + 12345,
              2147483648)
           MOVE WS-LCG TO WS-SEED
           COMPUTE WS-URAND = WS-SEED / 2147483648.0
           MOVE WS-URAND TO WS-CUM
           MOVE D-VOCAB TO WS-BEST
           PERFORM VARYING WS-SI FROM 1 BY 1 UNTIL WS-SI > D-VOCAB
              SUBTRACT WS-PROBS(WS-SI) FROM WS-CUM
              IF WS-CUM <= 0.0
                 MOVE WS-SI TO WS-BEST
                 EXIT PERFORM
              END-IF
           END-PERFORM
           .

      *> ---------------------------------------------------------------
      *> 6000-FORWARD: full transformer over WS-T new tokens.
      *> In: WS-EMB (T,D), WS-NP cached length.
      *> Out: WS-LOGA (T,V) logits, WS-H (1,V) last-position logits.
      *> ---------------------------------------------------------------
       6000-FORWARD.
           IF WS-LOGA NOT = 0
              CALL "shim_free" USING WS-LOGA
              MOVE 0 TO WS-LOGA
           END-IF
           IF WS-H NOT = 0
              CALL "shim_free" USING WS-H
              MOVE 0 TO WS-H
           END-IF
           COMPUTE WS-TC = WS-NP + WS-T
      *> x = emb + wpe[NP:NP+T]
           MOVE WS-NP TO SL-ST-D(1)
           MOVE 0 TO SL-ST-D(2)
           COMPUTE SL-SP-D(1) = WS-NP + WS-T
           MOVE D-NEMBD TO SL-SP-D(2)
           CALL "shim_slice" USING WS-Z(1) WS-W(2) ND-2D SL-ST-D(1)
                SL-SP-D(1) SL-SD-D(1)
           CALL "shim_add" USING WS-X WS-EMB WS-Z(1)
           CALL "shim_free" USING WS-Z(1)
           MOVE 0 TO WS-Z(1)
           IF WS-DBG = "Y"
              MOVE "results/d_x.f32" TO WS-DBNAME
              MOVE WS-X TO WS-DBGH
              PERFORM 8000-DUMP
           END-IF

           PERFORM VARYING WS-C FROM 0 BY 1 UNTIL WS-C >= D-NLAYER
              COMPUTE WS-WB = 2 + 8 * WS-C
              PERFORM 6100-ATTENTION
              PERFORM 6200-MLP
           END-PERFORM

           MOVE WS-W(19) TO WS-C1
           MOVE WS-W(20) TO WS-C2
           PERFORM 6300-LAYERNORM
      *> logits (T,V) = lnf(x) @ lm_head_t
           CALL "shim_matmul" USING WS-LOGA WS-H WS-W(21)
           CALL "shim_free" USING WS-H
           CALL "shim_free" USING WS-X
           MOVE 0 TO WS-X
           MOVE 0 TO WS-H
      *> last row -> (1,V)
           COMPUTE SL-ST-D(1) = WS-T - 1
           MOVE 0 TO SL-ST-D(2)
           MOVE WS-T TO SL-SP-D(1)
           MOVE D-VOCAB TO SL-SP-D(2)
           CALL "shim_slice" USING WS-H WS-LOGA ND-2D SL-ST-D(1)
                SL-SP-D(1) SL-SD-D(1)
           .

       6100-ATTENTION.
      *> h = LN1(x)
           COMPUTE WS-SLOT = WS-WB + 1
           MOVE WS-W(WS-SLOT) TO WS-C1
           ADD 1 TO WS-SLOT
           MOVE WS-W(WS-SLOT) TO WS-C2
           PERFORM 6300-LAYERNORM
           IF WS-DBG = "Y"
              MOVE "results/d_ln1.f32" TO WS-DBNAME
              MOVE WS-H TO WS-DBGH
              PERFORM 8000-DUMP
           END-IF
      *> qkv = h @ Wqkv
           COMPUTE WS-SLOT = WS-WB + 3
           CALL "shim_matmul" USING WS-QKV WS-H WS-W(WS-SLOT)
           CALL "shim_free" USING WS-H
           MOVE 0 TO WS-H

           IF WS-DBG = "Y"
              MOVE "results/d_qkv.f32" TO WS-DBNAME
              MOVE WS-QKV TO WS-DBGH
              PERFORM 8000-DUMP
           END-IF
      *> q -> (T,NH,HD) -> (NH,T,HD)
           MOVE 0 TO SL-ST-D(1) SL-ST-D(2)
           MOVE WS-T TO SL-SP-D(1)
           MOVE D-NEMBD TO SL-SP-D(2)
           CALL "shim_slice" USING WS-Z(2) WS-QKV ND-2D SL-ST-D(1)
                SL-SP-D(1) SL-SD-D(1)
           MOVE WS-T TO SH-QK-D(1)
           MOVE D-NHEAD TO SH-QK-D(2)
           MOVE D-HDIM TO SH-QK-D(3)
           CALL "shim_reshape" USING WS-Z(3) WS-Z(2) ND-3D SH-QK-D(1)
           CALL "shim_free" USING WS-Z(2)
           CALL "shim_transpose" USING WS-Q WS-Z(3) ND-3D PM-102-D
           CALL "shim_free" USING WS-Z(3)

           IF WS-DBG = "Y"
              MOVE "results/d_q.f32" TO WS-DBNAME
              MOVE WS-Q TO WS-DBGH
              PERFORM 8000-DUMP
           END-IF
      *> k -> (T,NH,HD) then append to cache
           MOVE D-NEMBD TO SL-ST-D(2)
           COMPUTE SL-SP-D(2) = 2 * D-NEMBD
           CALL "shim_slice" USING WS-Z(2) WS-QKV ND-2D SL-ST-D(1)
                SL-SP-D(1) SL-SD-D(1)
           CALL "shim_reshape" USING WS-Z(3) WS-Z(2) ND-3D SH-QK-D(1)
           CALL "shim_free" USING WS-Z(2)
           PERFORM 6400-CACHE-K

      *> v -> (T,NH,HD) then append to cache
           COMPUTE SL-ST-D(2) = 2 * D-NEMBD
           COMPUTE SL-SP-D(2) = 3 * D-NEMBD
           CALL "shim_slice" USING WS-Z(2) WS-QKV ND-2D SL-ST-D(1)
                SL-SP-D(1) SL-SD-D(1)
           CALL "shim_reshape" USING WS-Z(3) WS-Z(2) ND-3D SH-QK-D(1)
           CALL "shim_free" USING WS-Z(2)
           PERFORM 6450-CACHE-V
           CALL "shim_free" USING WS-QKV
           MOVE 0 TO WS-QKV

      *> kt: (TC,NH,HD) -> (NH,HD,TC)
           MOVE WS-TC TO SH-QKT-D(1)
           MOVE D-NHEAD TO SH-QKT-D(2)
           MOVE D-HDIM TO SH-QKT-D(3)
           CALL "shim_transpose" USING WS-Z(4) WS-KA ND-3D PM-120-D

      *> scores = q @ kt * 1/sqrt(HD)
           CALL "shim_matmul" USING WS-SC WS-Q WS-Z(4)
           CALL "shim_free" USING WS-Z(4)
           CALL "shim_free" USING WS-Q
           MOVE 0 TO WS-Q
           CALL "shim_mul" USING WS-Z(6) WS-SC KSCALE
           CALL "shim_free" USING WS-SC

      *> causal mask rows [NP, NP+T) x cols [0, TC)
           MOVE WS-NP TO SL-ST-D(1)
           MOVE 0 TO SL-ST-D(2)
           COMPUTE SL-SP-D(1) = WS-NP + WS-T
           MOVE WS-TC TO SL-SP-D(2)
           CALL "shim_slice" USING WS-Z(5) WS-W(22) ND-2D SL-ST-D(1)
                SL-SP-D(1) SL-SD-D(1)
           CALL "shim_add" USING WS-Z(7) WS-Z(6) WS-Z(5)
           CALL "shim_free" USING WS-Z(6)
           CALL "shim_free" USING WS-Z(5)

           IF WS-DBG = "Y"
              MOVE "results/d_sc.f32" TO WS-DBNAME
              MOVE WS-Z(7) TO WS-DBGH
              PERFORM 8000-DUMP
           END-IF
      *> softmax over keys
           CALL "shim_softmax_axis" USING WS-PR WS-Z(7) WS-AX2
           CALL "shim_free" USING WS-Z(7)

           IF WS-DBG = "Y"
              MOVE "results/d_p.f32" TO WS-DBNAME
              MOVE WS-PR TO WS-DBGH
              PERFORM 8000-DUMP
           END-IF
      *> o = p @ v ; v (TC,NH,HD) -> (NH,TC,HD)
           MOVE WS-TC TO SH-VT-D(1)
           MOVE D-NHEAD TO SH-VT-D(2)
           MOVE D-HDIM TO SH-VT-D(3)
           CALL "shim_transpose" USING WS-Z(8) WS-VA ND-3D PM-102-D
           CALL "shim_matmul" USING WS-Z(9) WS-PR WS-Z(8)
           CALL "shim_free" USING WS-PR
           CALL "shim_free" USING WS-Z(8)
           MOVE 0 TO WS-PR

      *> merge heads (NH,T,HD) -> (T,NH,HD) -> (T,D)
           CALL "shim_transpose" USING WS-Z(8) WS-Z(9) ND-3D PM-102-D
           CALL "shim_free" USING WS-Z(9)
           MOVE WS-T TO SH-TD-D(1)
           MOVE D-NEMBD TO SH-TD-D(2)
           CALL "shim_reshape" USING WS-AT WS-Z(8) ND-2D SH-TD-D(1)
           CALL "shim_free" USING WS-Z(8)

           IF WS-DBG = "Y"
              MOVE "results/d_attn.f32" TO WS-DBNAME
              MOVE WS-AT TO WS-DBGH
              PERFORM 8000-DUMP
           END-IF
      *> x = x + attn @ Wo
           COMPUTE WS-SLOT = WS-WB + 4
           CALL "shim_matmul" USING WS-Z(9) WS-AT WS-W(WS-SLOT)
           CALL "shim_free" USING WS-AT
           CALL "shim_add" USING WS-Z(10) WS-X WS-Z(9)
           CALL "shim_free" USING WS-Z(9)
           CALL "shim_free" USING WS-X
           MOVE WS-Z(10) TO WS-X
           IF WS-DBG = "Y"
              MOVE "results/d_res1.f32" TO WS-DBNAME
              MOVE WS-X TO WS-DBGH
              PERFORM 8000-DUMP
              MOVE "N" TO WS-DBG
           END-IF
           .

       6200-MLP.
      *> h = LN2(x)
           COMPUTE WS-SLOT = WS-WB + 5
           MOVE WS-W(WS-SLOT) TO WS-C1
           ADD 1 TO WS-SLOT
           MOVE WS-W(WS-SLOT) TO WS-C2
           PERFORM 6300-LAYERNORM
      *> fc
           COMPUTE WS-SLOT = WS-WB + 7
           CALL "shim_matmul" USING WS-Z(1) WS-H WS-W(WS-SLOT)
           CALL "shim_free" USING WS-H
      *> gelu: 0.5*h*(1+tanh(k*(h+0.044715*h^3)))
           CALL "shim_mul" USING WS-Z(2) WS-Z(1) WS-Z(1)
           CALL "shim_mul" USING WS-Z(3) WS-Z(2) WS-Z(1)
           CALL "shim_mul" USING WS-Z(2) WS-Z(3) KGELUA
           CALL "shim_add" USING WS-Z(3) WS-Z(1) WS-Z(2)
           CALL "shim_mul" USING WS-Z(2) WS-Z(3) KGELUK
           CALL "shim_tanh" USING WS-Z(3) WS-Z(2)
           CALL "shim_add" USING WS-Z(2) WS-Z(3) KONE
           CALL "shim_mul" USING WS-Z(3) WS-Z(1) KHALF
           CALL "shim_mul" USING WS-Z(4) WS-Z(3) WS-Z(2)
           CALL "shim_free" USING WS-Z(1)
           CALL "shim_free" USING WS-Z(2)
           CALL "shim_free" USING WS-Z(3)
      *> proj
           COMPUTE WS-SLOT = WS-WB + 8
           CALL "shim_matmul" USING WS-Z(1) WS-Z(4) WS-W(WS-SLOT)
           CALL "shim_free" USING WS-Z(4)
      *> residual
           CALL "shim_add" USING WS-Z(2) WS-X WS-Z(1)
           CALL "shim_free" USING WS-Z(1)
           CALL "shim_free" USING WS-X
           MOVE WS-Z(2) TO WS-X
           .

       6300-LAYERNORM.
      *> x -> mean, var(+eps), rsqrt, center, scale by gamma, shift by beta
           CALL "shim_mean_axis" USING WS-Z(1) WS-X WS-AX1 WS-ONE
           CALL "shim_var_axis" USING WS-Z(2) WS-X WS-AX1 WS-ONE
           CALL "shim_add" USING WS-Z(6) WS-Z(2) KEPS
           CALL "shim_free" USING WS-Z(2)
           CALL "shim_rsqrt" USING WS-Z(3) WS-Z(6)
           CALL "shim_free" USING WS-Z(6)
           CALL "shim_sub" USING WS-Z(4) WS-X WS-Z(1)
           CALL "shim_free" USING WS-Z(1)
           CALL "shim_mul" USING WS-Z(5) WS-Z(4) WS-Z(3)
           CALL "shim_free" USING WS-Z(4)
           CALL "shim_free" USING WS-Z(3)
           CALL "shim_mul" USING WS-Z(4) WS-Z(5) WS-C1
           CALL "shim_free" USING WS-Z(5)
           CALL "shim_add" USING WS-H WS-Z(4) WS-C2
           CALL "shim_free" USING WS-Z(4)
           .

       6400-CACHE-K.
      *> Z(3) = new k (T,NH,HD); concatenate along token axis into cache
           COMPUTE WS-SLOT = WS-C + 1
           MOVE WS-KC(WS-SLOT) TO WS-CH
           IF WS-CH = 0
              MOVE WS-Z(3) TO WS-KA
           ELSE
              CALL "shim_concat" USING WS-KA WS-CH WS-Z(3) WS-ZERO
              CALL "shim_free" USING WS-CH
           END-IF
           MOVE 0 TO WS-Z(3)
           MOVE WS-KA TO WS-KC(WS-SLOT)
           .

       6450-CACHE-V.
           COMPUTE WS-SLOT = WS-C + 1
           MOVE WS-VC(WS-SLOT) TO WS-CH
           IF WS-CH = 0
              MOVE WS-Z(3) TO WS-VA
           ELSE
              CALL "shim_concat" USING WS-VA WS-CH WS-Z(3) WS-ZERO
              CALL "shim_free" USING WS-CH
           END-IF
           MOVE 0 TO WS-Z(3)
           MOVE WS-VA TO WS-VC(WS-SLOT)
           .

       8000-DUMP.
           CALL "shim_to_f32" USING WS-NUM WS-DBGH WS-DBGF-B(1)
           CALL "shim_write_f32" USING WS-WROTE WS-DBPATH WS-DBGF-B(1)
                WS-NUM
           DISPLAY "  dumped " WS-DBNAME " n=" WS-NUM
           .

       9000-CLEANUP.
      *> weights only; scratch handles may alias and are released by the OS
           PERFORM VARYING WS-I FROM 1 BY 1 UNTIL WS-I > WS-NW
              IF WS-W(WS-I) NOT = 0
                 CALL "shim_free" USING WS-W(WS-I)
              END-IF
           END-PERFORM
           CALL "shim_mem_peak" USING WS-MEM
           DISPLAY "peak_mem_bytes=" WS-MEM
           .
