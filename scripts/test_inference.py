from predictor import predict_review, pretty_print_result


def main():
    sample_reviews = [
        "This movie was beautifully shot, the acting was excellent, and the music was amazing. I really enjoyed the emotional depth of the story.",
        "The film is great, but the ending reveals that the killer was actually the main character's brother, and the final twist changes everything.",
        "Amazing direction and performances. The pacing was a bit slow, but overall it was worth watching.",
        "At the end, the hero dies saving everyone, and the villain turns out to be his father.",
        "Nice movie."
    ]

    for idx, review in enumerate(sample_reviews, start=1):
        print("\n" + "#" * 60)
        print(f"TEST CASE {idx}")
        print("#" * 60)
        print("\nInput Review:")
        print(review)

        result = predict_review(review, model_dir="models")
        pretty_print_result(result)


if __name__ == "__main__":
    main()