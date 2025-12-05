#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

def normalize(seq):
    """Convert RNA → DNA and strip whitespace."""
    return seq.strip().upper().replace("U", "T")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    import argparse, sys
    programname = sys.argv[0]
    parser = argparse.ArgumentParser(description='Predict DNA shapes for any sequences. Input can be one single sequence or a FILE containing multiple sequences.\n\nFILE format: \nSEQ1\nSEQ2\nSEQ3\n...\n\nExamples:\npython '+programname+' --seq AAGGTAGT --feature MGW\
        \npython '+programname+'.py --file seq.txt --feature Roll --output seq_Roll.txt', formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--feature", dest = "feature", default = "MGW")
    parser.add_argument("--seq", dest = "seq")
    parser.add_argument("--file",dest = "file")
    parser.add_argument("--layer", default=4, dest = "layer", type = int)
    parser.add_argument("--output", dest = "output", default = "stdout")
    parser.add_argument("--batch_size", dest = "batch_size", default=2048, type = int)
    parser.add_argument("--gpu", dest = "gpu", action = "store_true")
    parser.add_argument("--showseq", dest = "showseq", action = "store_true")
    args = parser.parse_args()
    # Use local predictor instead of pip-installed package
    ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.insert(0, ROOT_DIR)

    # Force Python to use the local testing/deepDNAshape package
    BIN_DIR = os.path.dirname(__file__)
    ROOT_DIR = os.path.abspath(os.path.join(BIN_DIR, ".."))           # .../testing
    sys.path.insert(0, ROOT_DIR)                                      # so deepDNAshape/ is importable

    from deepDNAshape.predictor import predictor

    mode = "cpu" if args.gpu else "gpu"
    myPredictor = predictor(mode=mode)



    if args.seq:
        seq = normalize(args.seq)
        prediction = list(map(str, myPredictor.predict(args.feature, seq, args.layer)))
        if args.showseq:
            sys.stdout.write(seq + " ")
        sys.stdout.write(" ".join(prediction) + "\n")
        sys.exit(0)

    elif args.file:
        outputfa = False
        if args.output == "stdout":
            usefile = False
            fout = sys.stdout
        else:
            usefile = True
            if args.output.endswith(".fa") or args.output.endswith(".fasta"):
                outputfa = True
            fout = open(args.output, "w")

        # Load sequences
        data = []
        if args.file.endswith(".fa") or args.file.endswith(".fasta"):
            with open(args.file) as fin:
                seqname = ""
                storedSeq = ""
                for line in fin:
                    if len(line) > 0:
                        if line[0] == ">":
                            if seqname != "":
                                data.append((seqname, normalize(storedSeq)))
                            seqname = line
                            storedSeq = ""
                        else:
                            storedSeq += line.strip()
                if storedSeq != "":
                    data.append((seqname, normalize(storedSeq)))
        else:
            with open(args.file) as fin:
                index = 0
                for seq in fin:
                    norm = normalize(seq)
                    if norm:
                        data.append((">" + str(index) + "\n", norm))
                        index += 1

        seqBatch = []
        seqnames = []
        for seqname, seq in data:
            seqnames.append(seqname)
            seqBatch.append(seq)
            if len(seqBatch) == args.batch_size:
                prediction = myPredictor.predictBatch(args.feature, seqBatch, args.layer)
                for i, seq in enumerate(seqBatch):
                    if outputfa:
                        fout.write(seqnames[i])
                        if args.showseq:
                            fout.write(seq + ",")
                        fout.write(",".join(list(map(str, prediction[i]))) + "\n")
                    else:
                        if args.showseq:
                            fout.write(seq + " ")
                        fout.write(" ".join(list(map(str, prediction[i]))) + "\n")
                seqBatch = []
                seqnames = []

        if seqBatch:
            prediction = myPredictor.predictBatch(args.feature, seqBatch, args.layer)
            for i, seq in enumerate(seqBatch):
                if outputfa:
                    fout.write(seqnames[i])
                    if args.showseq:
                        fout.write(seq + ",")
                    fout.write(",".join(list(map(str, prediction[i]))) + "\n")
                else:
                    if args.showseq:
                        fout.write(seq + " ")
                    fout.write(" ".join(list(map(str, prediction[i]))) + "\n")

        if usefile:
            fout.close()

    else:
        parser.print_help(sys.stderr)
        sys.exit(1)
