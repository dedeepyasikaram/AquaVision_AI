// Shared AquaVision AI client utilities
function getCsrfToken() {
    const inputEl = document.querySelector('input[name="csrfmiddlewaretoken"]');
    if (inputEl && inputEl.value) {
        return inputEl.value;
    }
    const name = "csrftoken=";
    const decodedCookie = decodeURIComponent(document.cookie || "");
    const parts = decodedCookie.split(";");
    for (let i = 0; i < parts.length; i++) {
        let c = parts[i].trim();
        if (c.indexOf(name) === 0) {
            return c.substring(name.length, c.length);
        }
    }
    return "";
}
