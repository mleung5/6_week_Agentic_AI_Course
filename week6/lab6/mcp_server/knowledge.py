from shared.schemas import KnowledgeArticle

KB = [
    KnowledgeArticle(article_id="KB-101", title="VPN disconnects after 10 minutes",
        body="Reset the VPN profile and re-import the current configuration. Confirm the client version matches the approved baseline."),
    KnowledgeArticle(article_id="KB-142", title="Outlook fails to open after update",
        body="Clear the Outlook cache and repair the Office installation from the company portal."),
    KnowledgeArticle(article_id="KB-155", title="Printer shows offline",
        body="Power-cycle the printer, then remove and re-add it from the print server."),
        KnowledgeArticle(article_id="KB-160", title="Password reset and intranet access",
        body="Use the self-service password reset portal; if MFA is enrolled, re-authenticate after reset."),
    KnowledgeArticle(article_id="KB-171", title="Laptop overheating and fan noise",
        body="Check for blocked vents, update the thermal driver, and run the hardware diagnostic."),
    KnowledgeArticle(article_id="KB-180", title="Shared drive not accessible",
        body="Verify network drive mapping and group membership; remap the drive after permissions refresh."),
    KnowledgeArticle(article_id="KB-190", title="Teams audio drops on calls",
        body="Update the audio driver and disable exclusive-mode audio in the conferencing app settings."),
    KnowledgeArticle(article_id="KB-201", title="Folder access request",
        body="Submit an access request through the governance portal with manager approval."),
    KnowledgeArticle(article_id="KB-210", title="Monitor flicker via docking station",
        body="Update the dock firmware and try a known-good cable; test the monitor directly on the laptop."),
    KnowledgeArticle(article_id="KB-220", title="Company portal install failures",
        body="Confirm the device is compliant and the app is approved for your group; retry from the portal."),
    KnowledgeArticle(article_id="KB-230", title="External email delivery delay",
        body="Check the mail queue and the connector status; verify the recipient domain is not blocked."),
    ]

def lookup_knowledge(query: str, max_results: int = 3) -> list[KnowledgeArticle]:
    q_words = query.lower().split()
    scored = []
    for a in KB:
        text = (a.title + " " + a.body).lower()
        # Give higher weight to title matches
        title_score = sum(1 for w in q_words if w in a.title.lower())
        body_score = sum(1 for w in q_words if w in text)
        
        # Total score: title matches count double
        total_score = (title_score * 2) + body_score
        
        if total_score > 0:
            scored.append((total_score, a))
            
    # Sort by score descending
    scored.sort(key=lambda x: x[0], reverse=True)
    return [a for _, a in scored[:max_results]]