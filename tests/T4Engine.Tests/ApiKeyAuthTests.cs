using T4Engine.Server;
using Xunit;

namespace T4Engine.Tests;

public sealed class ApiKeyAuthTests
{
    [Theory]
    [InlineData(null, null)]
    [InlineData("", null)]
    [InlineData("   ", null)]
    [InlineData(null, "Bearer anything")]
    public void NoConfiguredKey_AllowsRequests(string? configured, string? header)
        => Assert.True(ApiKeyAuth.IsAuthorized(configured, header));

    [Theory]
    [InlineData("secret", "Bearer secret")]
    [InlineData("secret", "bearer secret")]
    [InlineData("secret", "Bearer   secret  ")]
    [InlineData("  secret  ", "Bearer secret")]
    public void MatchingBearerKey_AllowsRequests(string configured, string header)
        => Assert.True(ApiKeyAuth.IsAuthorized(configured, header));

    [Theory]
    [InlineData("secret", null)]
    [InlineData("secret", "")]
    [InlineData("secret", "secret")]
    [InlineData("secret", "Basic secret")]
    [InlineData("secret", "Bearer wrong")]
    [InlineData("secret", "Bearer secret-extra")]
    [InlineData("secret", "Bearer ")]
    public void MissingOrWrongKey_RejectsRequests(string configured, string? header)
        => Assert.False(ApiKeyAuth.IsAuthorized(configured, header));
}
