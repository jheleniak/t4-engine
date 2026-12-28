using System.Security.Cryptography;
using System.Text;

namespace T4Engine.Server;

/// <summary>
/// Optional bearer-token authentication for the local OpenAI-compatible server.
/// A null or empty configured key disables authentication for localhost-only use.
/// </summary>
public static class ApiKeyAuth
{
    public static bool IsAuthorized(string? configuredApiKey, string? authorizationHeader)
    {
        configuredApiKey = configuredApiKey?.Trim();
        if (string.IsNullOrEmpty(configuredApiKey))
            return true;

        if (string.IsNullOrEmpty(authorizationHeader))
            return false;

        const string prefix = "Bearer ";
        if (!authorizationHeader.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            return false;

        string supplied = authorizationHeader[prefix.Length..].Trim();
        if (supplied.Length == 0)
            return false;

        byte[] expectedBytes = Encoding.UTF8.GetBytes(configuredApiKey);
        byte[] suppliedBytes = Encoding.UTF8.GetBytes(supplied);
        return CryptographicOperations.FixedTimeEquals(expectedBytes, suppliedBytes);
    }
}
